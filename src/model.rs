//! Gemma 4 text decoder: embeddings, per-layer embeddings (PLE), sliding/global
//! attention with KV sharing, gated-GELU MLP (plus, in 26B-A4B, a router and 128 routed
//! GELU experts beside it), tied softcapped LM head.

use crate::config::TextConfig;
use crate::ggml::{GgmlType, GgufMatrix};
use crate::kernels::*;
use crate::prof::{self, Cat};
use crate::quant::{Q4Matrix, QKind, QMatrix, quantize_bf16, quantize_q4};
use crate::safetensors::{ModelFiles, Stored, TablePart};
use anyhow::{Context, Result, bail};

#[path = "model_gpu.rs"]
mod gpu_dec;
#[path = "model_hybrid.rs"]
mod gpu_hybrid;

/// Weight precision for the streamed (linear) weights.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Quant {
    Bf16,
    Q8,
    /// Q4_0 layer weights; the LM head and PLE projection stay Q8.
    Q4,
}

impl Quant {
    /// The stored quantized format, None for bf16.
    pub fn kind(self) -> Option<QKind> {
        match self {
            Quant::Bf16 => None,
            Quant::Q8 => Some(QKind::Q8),
            Quant::Q4 => Some(QKind::Q4),
        }
    }
    pub fn parse(s: &str) -> Option<Quant> {
        match s {
            "bf16" => Some(Quant::Bf16),
            "q8" => Some(Quant::Q8),
            "q4" => Some(Quant::Q4),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Quant::Bf16 => "bf16",
            Quant::Q8 => "q8",
            Quant::Q4 => "q4",
        }
    }
    /// The precision a pre-quantized checkpoint was written with (overrides `--quant`).
    /// MLX and compressed-tensors GPTQ checkpoints count as Q4.
    pub fn stored(files: &ModelFiles) -> Option<Quant> {
        files
            .metadata("oxinfer_quant")
            .and_then(Quant::parse)
            .or_else(|| (files.is_mlx() || files.is_gptq()).then_some(Quant::Q4))
            // (Muse Glimmer's INT4 release: packed 4-bit codes, loaded as affine Q4.)
            .or_else(|| files.has("lm_head.weight_packed").then_some(Quant::Q4))
    }
}

/// Precision of the embedding tables written by `--save-quantized` (rows are dequantized one
/// token at a time, so they are never streamed in full): `OXINFER_TABLE_QUANT=bf16|q8|q4`,
/// default the model precision.
pub fn table_quant(quant: Quant) -> Quant {
    std::env::var("OXINFER_TABLE_QUANT")
        .ok()
        .and_then(|v| Quant::parse(&v))
        .unwrap_or(quant)
}

/// An embedding table `[rows, cols]` read one row at a time: borrowed bf16 or pre-quantized.
#[non_exhaustive]
pub enum Table<'a> {
    Bf16(&'a [u16]),
    Q8(QMatrix),
    Q4(Q4Matrix),
    /// A GGUF table in any `GgmlType`, dequantized row by row.
    Gguf(GgufMatrix),
    /// Pre-quantized rows kept by the browser host, fetched one row per lookup.
    /// Values and scales can sit in different shards, hence two files.
    Host {
        qf: crate::fsx::HostFile,
        sf: crate::fsx::HostFile,
        kind: QKind,
        q_off: u64,
        s_off: u64,
        cols: usize,
    },
    /// An MLX affine-quantized table, dequantized row by row from the checkpoint.
    Mlx {
        parts: [crate::safetensors::TablePart<'a>; 3],
        q: crate::safetensors::MlxQuant,
    },
    /// A table of Hadamard-latent rows (see [`crate::hadamard`]): each row read is transformed back.
    Folded(Box<Table<'a>>, std::sync::Arc<crate::hadamard::Fold>),
    /// A table with runtime LoRA updates of its rows (see [`crate::lora::EmbedDelta`]).
    Adapted(Box<Table<'a>>, Box<crate::lora::EmbedDelta>),
    /// A LookAtMyQuant embedding of row buckets of different formats ([`crate::lamq`]).
    Lamq(Box<crate::lamq::LamqTable<'a>>),
}

/// A save-only load can borrow a float matrix and skip allocating
/// the BF16 copy the writer will round and quantize in stripes.
fn planned_float<'a>(files: &'a ModelFiles, name: &str, q: Quant) -> Result<Option<(GgmlType, &'a [u8])>> {
    if !files.defer_quantization {
        return Ok(None);
    }
    let Some(k) = q.kind() else { return Ok(None) };
    let kind = match files.info(name).map(|t| t.dtype.as_str()) {
        Some("F16") => GgmlType::F16,
        Some("F32") => GgmlType::F32,
        _ => return Ok(None),
    };
    let bytes = files.bytes(name)?;
    files.mark_quant(name, k);
    Ok(Some((kind, bytes)))
}

impl<'a> Table<'a> {
    /// A GGUF table's raw bytes (`rows` rows of `cols` elements of `kind`), borrowed for 'a.
    pub fn from_gguf(kind: GgmlType, bytes: &'a [u8], rows: usize, cols: usize) -> Result<Self> {
        if kind == GgmlType::BF16 && bytes.len() == rows * cols * 2 && (bytes.as_ptr() as usize).is_multiple_of(2) {
            // SAFETY: length and alignment checked; any bit pattern is a valid u16.
            return Ok(Table::Bf16(unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const u16, rows * cols)
            }));
        }
        // SAFETY: Table<'a> cannot outlive `bytes`.
        Ok(Table::Gguf(unsafe { GgufMatrix::borrowed(kind, bytes, rows, cols)? }))
    }

    /// The memory row `r` (of `cols` values) is read from, for tables that borrow mapped
    /// memory (weight streaming reads these spans ahead of the lookup).
    pub fn row_ranges(&self, r: usize, cols: usize) -> Vec<(usize, usize)> {
        self.row_spans(r, cols).collect()
    }

    /// At most three spans (MLX codes, scales and biases). Streaming an
    /// n-gram prompt gathers many rows into a single buffer.
    pub(crate) fn row_spans(&self, r: usize, cols: usize) -> impl Iterator<Item = (usize, usize)> + use<> {
        fn span<T>(v: &[T]) -> (usize, usize) {
            (v.as_ptr() as usize, std::mem::size_of_val(v))
        }
        let mut spans = [(0, 0); 3];
        let mut n = 0;
        let mut push = |s| {
            spans[n] = s;
            n += 1;
        };
        let bpr = cols / crate::quant::QBLOCK;
        match self {
            Table::Bf16(w) => push(span(&w[r * cols..(r + 1) * cols])),
            Table::Q8(m) => {
                push(span(&m.q[r * cols..(r + 1) * cols]));
                push(span(&m.scales[r * bpr..(r + 1) * bpr]));
            }
            Table::Q4(m) => {
                push(span(&m.q[r * cols / 2..(r + 1) * cols / 2]));
                push(span(&m.scales[r * bpr..(r + 1) * bpr]));
            }
            // An interleaved table's row is spread over its group of four rows.
            Table::Gguf(m) if m.x4 => {
                let gb = 4 * m.row_bytes();
                push(span(&m.data[r / 4 * gb..(r / 4 + 1) * gb]));
            }
            Table::Gguf(m) => push(span(m.row(r))),
            Table::Mlx { parts, q } => {
                let group_bytes = cols / q.group * 2;
                for (part, bytes) in parts.iter().zip([cols * q.bits / 8, group_bytes, group_bytes]) {
                    if let TablePart::Mem(b) = part {
                        push(span(&b[r * bytes..(r + 1) * bytes]));
                    }
                }
            }
            Table::Host { .. } | Table::Lamq(_) => {}
            Table::Folded(t, _) | Table::Adapted(t, _) => return t.row_spans(r, cols),
        }
        spans.into_iter().take(n)
    }

    /// A row of the common in-memory MLX lookup tables. Access scales
    /// and codes as bytes so even unaligned shards need no temporary copy.
    fn mlx_row(parts: &[TablePart<'_>; 3], q: crate::safetensors::MlxQuant, r: usize, out: &mut [f32]) -> bool {
        let [TablePart::Mem(w), TablePart::Mem(scales), TablePart::Mem(biases)] = parts else {
            return false;
        };
        if !q.byte_groups() {
            return false;
        }
        // Specialize the two common BF16 layouts once per lookup.
        // Dispatching on bit width per group costs more than loading
        // a vector of adjacent bytes.
        #[inline(always)]
        fn read([w, scales, biases]: [&[u8]; 3], group: usize, bits: usize, half: [bool; 2], r: usize, out: &mut [f32]) {
            let n = out.len();
            let bytes = group * bits / 8;
            let base = r * (n / group);
            let scale = |d: &[u8], g: usize, half| crate::quant::mlx_f32(u16::from_le_bytes([d[g * 2], d[g * 2 + 1]]), half);
            for (i, dst) in out.chunks_exact_mut(group).enumerate() {
                let g = base + i;
                let (s, b) = (scale(scales, g, half[0]), scale(biases, g, half[1]));
                let codes = &w[g * bytes..(g + 1) * bytes];
                crate::quant::mlx_group(codes, bits, s, b, dst, |x| x);
            }
        }
        let data = [*w, *scales, *biases];
        #[cfg(target_arch = "x86_64")]
        if !q.half.contains(&true) && matches!(q.bits, 4 | 8) && q.group.is_multiple_of(16) && crate::kernels::simd::avx2() {
            // SAFETY: AVX2 checked, supported BF16 layout and whole vectors per group.
            unsafe { crate::quant::mlx_lookup(data, q.group, q.bits, r, out) };
            return true;
        }
        match (q.bits, q.half) {
            (4, [false, false]) => read(data, q.group, 4, [false; 2], r, out),
            (8, [false, false]) => read(data, q.group, 8, [false; 2], r, out),
            _ => read(data, q.group, q.bits, q.half, r, out),
        }
        true
    }

    /// Row `r` (of length `out.len()`) as f32.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let n = out.len();
        match self {
            Table::Bf16(w) => {
                for (o, &v) in out.iter_mut().zip(&w[r * n..(r + 1) * n]) {
                    *o = bf16_to_f32(v);
                }
            }
            Table::Q8(m) => crate::quant::dequantize_rows(m, r, r + 1, out),
            Table::Q4(m) => crate::quant::dequantize_rows_q4(m, r, r + 1, out),
            Table::Folded(t, f) => {
                t.row(r, out);
                f.unfold(out);
            }
            Table::Adapted(t, d) => {
                t.row(r, out);
                d.add_row(r, out);
            }
            Table::Gguf(m) => m.dequantize_rows(r, r + 1, out),
            Table::Lamq(t) => t.row(r, out),
            Table::Mlx { parts, q } => {
                if Self::mlx_row(parts, *q, r, out) {
                    return;
                }
                let (wb, gb) = (n * q.bits / 8, n / q.group * 2);
                let mut w = vec![0u32; wb / 4];
                let mut sb = vec![0u16; gb / 2];
                let mut bb = vec![0u16; gb / 2];
                let as_bytes = |v: &mut [u16]| unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 2) };
                let ok = parts[0]
                    .read(r * wb, unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr() as *mut u8, wb) })
                    .and_then(|_| parts[1].read(r * gb, as_bytes(&mut sb)))
                    .and_then(|_| parts[2].read(r * gb, as_bytes(&mut bb)));
                if let Err(e) = ok {
                    panic!("table row {r}: {e}");
                }
                crate::quant::mlx_dequant_row_typed(&w, &sb, &bb, q.bits, q.group, q.half, out);
            }
            &Table::Host {
                qf,
                sf,
                kind,
                q_off,
                s_off,
                cols,
            } => {
                use crate::quant::{PageVec, QBLOCK};
                let bpr = cols / QBLOCK;
                let (qb, sb) = match kind {
                    QKind::Q8 => (cols, bpr * 4),
                    QKind::Q4 => (cols / 2, bpr * 2),
                };
                let mut buf = PageVec::<u64>::zeroed((qb + sb).div_ceil(8));
                let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, qb + sb) };
                let (qbuf, sbuf) = bytes.split_at_mut(qb);
                let ok = crate::fsx::read_host(qf, q_off + (r * qb) as u64, qbuf)
                    .and_then(|_| crate::fsx::read_host(sf, s_off + (r * sb) as u64, sbuf));
                if let Err(e) = ok {
                    panic!("table row {r}: {e}");
                }
                // One-row matrices over the scratch buffer (scales sit right after the values,
                // which keeps them aligned because `qb` is a multiple of 16).
                unsafe {
                    match kind {
                        QKind::Q8 => {
                            let q = std::slice::from_raw_parts(qbuf.as_ptr() as *const i8, qb);
                            let sc = std::slice::from_raw_parts(sbuf.as_ptr() as *const f32, bpr);
                            let m = QMatrix {
                                q: crate::quant::QBuf::borrowed(q),
                                scales: crate::quant::QBuf::borrowed(sc),
                                n_out: 1,
                                n_in: cols,
                            };
                            crate::quant::dequantize_rows(&m, 0, 1, out);
                        }
                        QKind::Q4 => {
                            let sc = std::slice::from_raw_parts(sbuf.as_ptr() as *const u16, bpr);
                            let m = Q4Matrix {
                                q: crate::quant::QBuf::borrowed(qbuf),
                                scales: crate::quant::QBuf::borrowed(sc),
                                n_out: 1,
                                n_in: cols,
                                offsets: None,
                            };
                            crate::quant::dequantize_rows_q4(&m, 0, 1, out);
                        }
                    }
                }
            }
        }
    }

    /// Bytes held in memory by this table (0 when the host keeps it).
    pub fn bytes(&self) -> usize {
        match self {
            Table::Bf16(w) => w.len() * 2,
            Table::Q8(m) => m.bytes(),
            Table::Q4(m) => m.bytes(),
            Table::Gguf(m) => m.bytes(),
            Table::Folded(t, _) => t.bytes(),
            Table::Adapted(t, d) => t.bytes() + d.bytes(),
            Table::Lamq(t) => t.bytes(),
            Table::Host { .. } => 0,
            Table::Mlx { parts, .. } => parts
                .iter()
                .map(|p| match p {
                    crate::safetensors::TablePart::Mem(b) => b.len(),
                    crate::safetensors::TablePart::Host(..) => 0,
                })
                .sum(),
        }
    }

    /// Adds a runtime LoRA update of the rows (after any already attached).
    pub fn add_lora(&mut self, d: Box<crate::lora::EmbedDelta>) {
        if let Table::Adapted(_, e) = self {
            e.push(d);
            return;
        }
        let t = std::mem::replace(self, Table::Bf16(&[]));
        *self = Table::Adapted(Box::new(t), d);
    }

    /// Loads table `full` (`[rows, cols]`): the pre-quantized form when the checkpoint has one,
    /// otherwise bf16, recording `store_as` for `--save-quantized`.
    pub fn load(files: &'a ModelFiles, full: &str, rows: usize, cols: usize, store_as: Quant) -> Result<Self> {
        if let Some(p) = files.lamq()
            && full == "model.language_model.embed_tokens.weight"
        {
            return p.embed_table();
        }
        let t = Self::load_stored(files, full, rows, cols, store_as)?;
        Ok(match files.fold(full, true) {
            Some(f) => Table::Folded(Box::new(t), f),
            None => t,
        })
    }

    fn load_stored(files: &'a ModelFiles, full: &str, rows: usize, cols: usize, store_as: Quant) -> Result<Self> {
        files.note_use(full, false, true);
        if let Some(g) = files.ggml_cpu(full, rows, cols) {
            let (kind, bytes, x4) = g?;
            if x4 {
                // The tensor is also a matmul weight (a tied LM head), interleaved for it.
                // SAFETY: Table<'a> cannot outlive `bytes`.
                return Ok(Table::Gguf(unsafe { GgufMatrix::borrowed_interleaved(kind, bytes, rows, cols)? }));
            }
            return Table::from_gguf(kind, bytes, rows, cols).with_context(|| format!("tensor {full}"));
        }
        for kind in [QKind::Q8, QKind::Q4] {
            let (qn, sn) = (format!("{full}.{}", kind.suffix()), format!("{full}.{}s", kind.suffix()));
            if let (Some((qf, q_off)), Some((sf, s_off))) = (files.host_tensor(&qn), files.host_tensor(&sn)) {
                let bpr = cols / crate::quant::QBLOCK;
                let (qshape, sdt) = match kind {
                    QKind::Q8 => (vec![rows, cols], "F32"),
                    QKind::Q4 => (vec![rows, cols / 2], "F16"),
                };
                let (qi, si) = (files.info(&qn).unwrap(), files.info(&sn).unwrap());
                if qi.shape != qshape || si.shape != [rows, bpr] || si.dtype != sdt {
                    bail!(
                        "table {full}: stored shapes {:?} / {:?} do not match [{rows}, {cols}]",
                        qi.shape,
                        si.shape
                    );
                }
                files.mark_quant(full, kind);
                return Ok(Table::Host {
                    qf,
                    sf,
                    kind,
                    q_off,
                    s_off,
                    cols,
                });
            }
        }
        if let (Some(q), Some(parts)) = (files.mlx(full), files.mlx_parts(full)) {
            let info = files.info(full).unwrap();
            if info.shape != [rows, cols] {
                bail!("table {full} has shape {:?}, expected [{rows}, {cols}]", info.shape);
            }
            return Ok(Table::Mlx { parts, q });
        }
        if let Some(t) = crate::comfy_quant::table(files, full, rows, cols)? {
            return Ok(t);
        }
        if let Some(m) = files.gptq_q4(full, rows, cols)? {
            return Ok(Table::Q4(m));
        }
        if let Some(m) = crate::glimmer::packed_q4(files, full, rows, cols)? {
            return Ok(Table::Q4(m));
        }
        // (An NVFP4 table, as Muse Glimmer's ModelOpt package stores its embedding.)
        if !files.has(&format!("{full}_packed")) && is_nvfp4(files, full) {
            // SAFETY: Table<'a> cannot outlive the checkpoint.
            return Ok(Table::Gguf(unsafe { nvfp4_matrix(files, full, rows, cols)? }));
        }
        // SAFETY: the table borrows `files` for 'a, which outlives every model holding it.
        if let Some(st) = unsafe { files.quantized(full, rows, cols)? } {
            return Ok(match st {
                Stored::Q8(m) => Table::Q8(m),
                Stored::Q4(m) => Table::Q4(m),
            });
        }
        // (An EXL3 table: decoded into bf16 once.)
        if let Some(w) = crate::exl3::bf16(files, full, rows, cols)? {
            files.keep_converted(full);
            return Ok(Table::Bf16(w));
        }
        let info = files.info(full).with_context(|| format!("missing tensor {full}"))?;
        if info.shape.iter().product::<usize>() != rows * cols {
            bail!("tensor {full} has shape {:?}, expected [{rows}, {cols}]", info.shape);
        }
        let store_as = if files.is_gptq() { Quant::Bf16 } else { store_as };
        if let Some((kind, bytes)) = planned_float(files, full, store_as)? {
            return Table::from_gguf(kind, bytes, rows, cols);
        }
        let w = files.bf16(full)?;
        // (The rows are read from this slice from now on: a float checkpoint's bf16 copy must
        // outlive the quantizing of a tied LM head from the same tensor.)
        files.keep_converted(full);
        if let Some(k) = store_as.kind() {
            files.mark_quant(full, k);
        }
        Ok(Table::Bf16(w))
    }
}

/// A streamed linear weight `[n_out, n_in]` named `full`: pre-quantized from the checkpoint when
/// present (zero-copy), otherwise bf16 quantized to `q` at load (and recorded for `--save-quantized`).
pub fn load_lin<'a>(files: &'a ModelFiles, full: &str, n_out: usize, n_in: usize, q: Quant) -> Result<Lin<'a>> {
    // A LookAtMyQuant pack's packed linears (the others are its steering file's tensors).
    if let Some(p) = files.lamq()
        && let Some(l) = p.lin(files, full, n_out, n_in)?
    {
        return Ok(l);
    }
    let mut l = load_lin_stored(files, full, n_out, n_in, q)?;
    // A ComfyUI weight brings its own input transform (rotation, `pre_quant_scale`).
    if let Some(f) = files.fold(full, false) {
        l.fold = Some(f);
    }
    Ok(l)
}

fn load_lin_stored<'a>(files: &'a ModelFiles, full: &str, n_out: usize, n_in: usize, q: Quant) -> Result<Lin<'a>> {
    files.note_use(full, true, false);
    // GGUF: used in its own format whatever `q` asks for.
    if let Some(g) = files.ggml_cpu(full, n_out, n_in) {
        let (kind, bytes, x4) = g?;
        if kind == GgmlType::NVFP4
            && let Some(scale) = files.gguf_nvfp4_scale(full)?
        {
            // Like a saved ModelOpt checkpoint, the file already contains
            // complete 36-byte blocks. Keep them mapped and scale the result.
            debug_assert!(!x4);
            // SAFETY: Lin<'a> borrows the checkpoint for 'a.
            let data = unsafe { crate::quant::QBuf::borrowed(bytes) };
            return Ok(Lin::gguf(nvfp4_with_factor(data, scale, n_out, n_in)?));
        }
        if x4 {
            // SAFETY: Lin<'a> cannot outlive `bytes`.
            return Ok(Lin::gguf(unsafe { GgufMatrix::borrowed_interleaved(kind, bytes, n_out, n_in)? }));
        }
        return Lin::from_gguf(kind, bytes, n_out, n_in).with_context(|| format!("tensor {full}"));
    }
    // SAFETY: the matrix borrows `files` for 'a, which outlives every model holding it.
    if let Some(st) = unsafe { files.quantized(full, n_out, n_in)? } {
        return Ok(match st {
            Stored::Q8(m) => Lin::q8(m),
            Stored::Q4(m) => Lin::q4(m),
        });
    }
    // MLX 4-bit: repacked as affine Q4 whatever `q` asks for (other widths dequantize to bf16 below).
    if let Some(m) = files.mlx_q4(full, n_out, n_in)? {
        return Ok(Lin::q4(m));
    }
    // ComfyUI's `comfy_quant` weights (int8 with ConvRot, W6A8, its NVFP4 packing).
    if let Some(l) = crate::comfy_quant::lin(files, full, n_out, n_in)? {
        return Ok(l);
    }
    if let Some(m) = files.gptq_q4(full, n_out, n_in)? {
        return Ok(Lin::q4(m));
    }
    // Muse Glimmer's INT4 release: packed codes with a fractional zero point, as affine Q4.
    if let Some(m) = crate::glimmer::packed_q4(files, full, n_out, n_in)? {
        return Ok(Lin::q4(m));
    }
    // MXFP4 (compressed-tensors): repacked into ggml's MXFP4 blocks.
    if is_mxfp4(files, full) {
        return Ok(Lin::gguf(mxfp4_matrix(files, full, n_out, n_in)?));
    }
    // NVFP4 (compressed-tensors or ModelOpt): repacked into ggml's NVFP4 blocks.
    if is_nvfp4(files, full) {
        // SAFETY: Lin<'a> cannot outlive the checkpoint.
        return Ok(Lin::gguf(unsafe { nvfp4_matrix(files, full, n_out, n_in)? }));
    }
    // EXL3 (ExLlamaV3's trellis): decoded into bf16, then as a float checkpoint's matrix.
    if let Some(w) = crate::exl3::bf16(files, full, n_out, n_in)? {
        let lin = match q {
            Quant::Bf16 => {
                files.keep_converted(full);
                return Ok(Lin::bf16(w));
            }
            Quant::Q8 => Lin::q8(quantize_bf16(w, n_out, n_in)),
            Quant::Q4 => Lin::q4(quantize_q4(w, n_out, n_in)),
        };
        // SAFETY: `w` is not used past this point, and the quantized matrix owns its data.
        unsafe { files.forget_converted(full) };
        return Ok(lin);
    }
    let info = files.info(full).with_context(|| format!("missing tensor {full}"))?;
    if info.shape != [n_out, n_in] {
        bail!("tensor {full} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
    }
    // compressed-tensors `int-quantized` (W8A8, a factor per output row in `.weight_scale`):
    // the int8 rows as stored.
    if info.dtype == "I8"
        && let Some(base) = full.strip_suffix(".weight")
        && files
            .info(&format!("{base}.weight_scale"))
            .is_some_and(|i| i.shape.iter().product::<usize>() == n_out)
    {
        let s = files.f32(&format!("{base}.weight_scale"))?;
        let mut p = crate::quant::PageVec::<f32>::zeroed(n_out);
        p.copy_from_slice(&s);
        files.note_use(&format!("{base}.weight_scale"), true, false);
        // SAFETY: the matrix borrows `files` for 'a, which outlives every model holding it.
        let m = GgufMatrix::i8(unsafe { crate::quant::QBuf::borrowed(files.bytes(full)?) }, p.into(), n_out, n_in)
            .with_context(|| format!("tensor {full}"))?;
        return Ok(Lin::gguf(m));
    }
    // FP8 block-quantized (DeepSeek / Mistral checkpoints): used as stored, zero-copy.
    if info.dtype == "F8_E4M3" {
        // compressed-tensors `float-quantized` (llm-compressor's FP8 schemes): a factor per output
        // row in `.weight_scale` instead of block divisors in `.weight_scale_inv`.
        if let Some(base) = full.strip_suffix(".weight")
            && !files.has(&format!("{base}.weight_scale_inv"))
            && files.has(&format!("{base}.weight_scale"))
        {
            return fp8_scaled(files, full, n_out, n_in);
        }
        return Ok(Lin::gguf(fp8_matrix(files, full, n_out, n_in)?));
    }
    // The GPTQ recipe intentionally leaves sensitive layers in floating point.
    let q = if files.is_gptq() { Quant::Bf16 } else { q };
    if let Some((kind, bytes)) = planned_float(files, full, q)? {
        return Lin::from_gguf(kind, bytes, n_out, n_in);
    }
    let w = files.bf16(full)?;
    if let Some(k) = q.kind() {
        files.mark_quant(full, k);
        if files.defer_quantization && info.dtype == "BF16" && info.mlx.is_none() {
            return Ok(Lin::bf16(w));
        }
    }
    let lin = match q {
        Quant::Bf16 => {
            files.keep_converted(full);
            return Ok(Lin::bf16(w));
        }
        Quant::Q8 => Lin::q8(quantize_bf16(w, n_out, n_in)),
        Quant::Q4 => Lin::q4(quantize_q4(w, n_out, n_in)),
    };
    if info.dtype == "F32" || info.dtype == "F16" {
        // The bf16 copy of a float checkpoint's matrix is not needed once quantized (a 130 GB
        // float32 release would otherwise keep 65 GB of them).
        // SAFETY: `w` is not used past this point, and the quantized matrix owns its data.
        unsafe { files.forget_converted(full) };
    }
    Ok(lin)
}

/// An FP8 E4M3 weight `full` (`[n_out, n_in]`) with its block scales: `full` minus `.weight`
/// plus `.weight_scale_inv` (f32 or bf16, one per square block, 128 x 128 or whatever block the
/// scale grid's shape implies), borrowed from the mapped file where it can be.
pub(crate) fn fp8_matrix(files: &ModelFiles, full: &str, n_out: usize, n_in: usize) -> Result<GgufMatrix> {
    let sname = match full.strip_suffix(".weight") {
        Some(b) => format!("{b}.weight_scale_inv"),
        None => format!("{full}_scale_inv"),
    };
    let si = files.info(&sname).with_context(|| format!("FP8 tensor {full} has no {sname}"))?;
    let [sr, sc] = si.shape[..] else {
        bail!("{sname}: scale shape {:?}", si.shape);
    };
    // Square blocks (DeepSeek-style 128 x 128), or MXFP8's runs of 32 along each row.
    let block = [128usize, 64, 256, 32, 16, 512]
        .into_iter()
        .find(|&b| n_out.div_ceil(b) == sr && n_in.div_ceil(b) == sc)
        .map(|b| (b, b))
        .or_else(|| (sr == n_out && sc > 0 && n_in.div_ceil(n_in.div_ceil(sc)) == sc).then(|| (1, n_in.div_ceil(sc))))
        .with_context(|| format!("{sname}: scale grid {:?} fits no block of [{n_out}, {n_in}]", si.shape))?;
    let data = files.bytes(full)?;
    if (si.dtype == "U8" || si.dtype == "F8_E8M0") && crate::ggml::e8m0_in_place() {
        // MXFP8 on the CPU: the exponent bytes borrowed from the file.
        let b = files.bytes(&sname)?;
        files.note_use(&sname, true, false);
        // SAFETY: both borrow `files`, which outlives every model holding the matrix.
        return unsafe {
            GgufMatrix::fp8_e8m0(
                crate::quant::QBuf::borrowed(data),
                crate::quant::QBuf::borrowed(b),
                n_out,
                n_in,
                block,
            )
        };
    }
    let scales: crate::quant::QBuf<f32> = {
        let b = files.bytes(&sname)?;
        if si.dtype == "U8" || si.dtype == "F8_E8M0" {
            // MXFP8: E8M0 power-of-two exponents.
            let mut p = crate::quant::PageVec::<f32>::zeroed(b.len());
            for (d, &e) in p.iter_mut().zip(b) {
                *d = if e == 255 { f32::NAN } else { (2f32).powi(e as i32 - 127) };
            }
            p.into()
        } else if si.dtype == "F32" && (b.as_ptr() as usize).is_multiple_of(4) {
            // SAFETY: aligned f32 data borrowed from `files`, which outlives the matrix.
            unsafe { crate::quant::QBuf::borrowed(std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4)) }
        } else {
            let v = files.f32(&sname)?;
            let mut p = crate::quant::PageVec::<f32>::zeroed(v.len());
            p.copy_from_slice(&v);
            p.into()
        }
    };
    files.note_use(&sname, true, false);
    // SAFETY: the weight borrows `files`, which outlives every model holding it.
    GgufMatrix::fp8(unsafe { crate::quant::QBuf::borrowed(data) }, scales, n_out, n_in, block)
}

/// An FP8 E4M3 weight `wn` (`<module>.weight`, `[n_out, n_in]`) of a "scaled" checkpoint, used as
/// stored: the bytes borrowed from the file, times `<module>.scale_weight` (ComfyUI) or
/// `<module>.weight_scale` (lightx2v, and ComfyUI's `comfy_quant` files), a scalar or one value
/// per output row; no scale tensor means 1.
pub(crate) fn fp8_scaled<'a>(files: &'a ModelFiles, wn: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
    let info = files.info(wn).with_context(|| format!("missing tensor {wn}"))?;
    if info.shape != [n_out, n_in] {
        bail!("tensor {wn} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
    }
    let base = wn.strip_suffix(".weight").unwrap_or(wn);
    let sname = [format!("{base}.scale_weight"), format!("{base}.weight_scale")]
        .into_iter()
        .find(|n| files.has(n));
    let (scales, block) = match &sname {
        Some(n) => {
            let v = files.f32(n)?;
            match v.len() {
                1 => (v, (n_out, n_in)),
                l if l == n_out => (v, (1, n_in)),
                l => bail!("{n}: {l} scales for a [{n_out}, {n_in}] weight (expected 1 or {n_out})"),
            }
        }
        None => (vec![1.0], (n_out, n_in)),
    };
    let mut sp = crate::quant::PageVec::<f32>::zeroed(scales.len());
    sp.copy_from_slice(&scales);
    files.note_use(wn, true, false);
    let data = files.bytes(wn)?;
    // SAFETY: the weight borrows `files` for 'a, which outlives every model holding it.
    let m = crate::ggml::GgufMatrix::fp8(unsafe { crate::quant::QBuf::borrowed(data) }, sp.into(), n_out, n_in, block)
        .with_context(|| format!("tensor {wn}"))?;
    Ok(Lin::gguf(m))
}

/// Whether `full` is a compressed-tensors MXFP4 weight (`mxfp4-pack-quantized`, the routed experts
/// of Kimi K3): `.weight_packed` with one E8M0 scale byte per 32 values (`.weight_scale`, U8) and
/// no tensor-wide scale.
pub(crate) fn is_mxfp4(files: &ModelFiles, full: &str) -> bool {
    let Some(base) = full.strip_suffix(".weight") else { return false };
    // compressed-tensors' `.weight_packed`, or the codes in a U8 `.weight` (RadixArk's
    // GLM-5.4-MXFP4-FP8; ModelOpt's NVFP4 has a `.weight_scale_2` and E4M3 scales).
    (files.has(&format!("{base}.weight_packed"))
        || (files.info(full).is_some_and(|i| i.dtype == "U8") && !files.has(&format!("{base}.weight_scale_2"))))
        && files.info(&format!("{base}.weight_scale")).is_some_and(|i| i.dtype == "U8")
        && !files.has(&format!("{base}.weight_global_scale"))
}

/// An MXFP4 weight (`.weight_packed` `[n_out, n_in / 2]`: E2M1 codes, value `2i` in the low
/// nibble of byte `i` and `2i + 1` in the high one; `.weight_scale` `[n_out, n_in / 32]`: an E8M0
/// exponent per 32 values) repacked into ggml's MXFP4 blocks (the scale byte, then 16 bytes with
/// value `j` in the low nibble and `j + 16` in the high one). Only bits move: the codes index the
/// same values.
pub(crate) fn mxfp4_matrix(files: &ModelFiles, full: &str, n_out: usize, n_in: usize) -> Result<GgufMatrix> {
    mxfp4_source(files, full, n_out, n_in)?.matrix()
}

/// A 4-bit weight as its release stores it (MXFP4 or NVFP4, see [`mxfp4_matrix`] and
/// [`nvfp4_matrix`]): borrowed codes and scales, repacked into ggml's blocks by
/// [`Self::matrix`] or, into memory of the caller's, by [`Self::repack`] (the same bytes).
pub(crate) struct Fp4Source<'a> {
    /// NVFP4's tensor-wide factor (None: MXFP4).
    pub nvfp4: Option<f32>,
    pub packed: &'a [u8],
    pub scales: &'a [u8],
    pub n_out: usize,
    pub n_in: usize,
}

impl Fp4Source<'_> {
    pub fn kind(&self) -> crate::ggml::GgmlType {
        match self.nvfp4 {
            Some(_) => crate::ggml::GgmlType::NVFP4,
            None => crate::ggml::GgmlType::MXFP4,
        }
    }

    /// Bytes of the repacked matrix.
    pub fn repacked_bytes(&self) -> usize {
        self.n_out * self.kind().row_bytes(self.n_in)
    }

    /// The repacked blocks into `out` ([`Self::repacked_bytes`] long).
    pub fn repack(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), self.repacked_bytes());
        match self.nvfp4 {
            Some(_) => nvfp4_repack(self.packed, self.scales, out),
            None => mxfp4_repack(self.packed, self.scales, out),
        }
    }

    /// The matrix over repacked blocks `data` ([`Self::repacked_bytes`] long).
    pub fn over(&self, data: crate::quant::QBuf<u8>) -> Result<GgufMatrix> {
        match self.nvfp4 {
            Some(f) => nvfp4_with_factor(data, f, self.n_out, self.n_in),
            None => GgufMatrix::new(crate::ggml::GgmlType::MXFP4, data, self.n_out, self.n_in),
        }
    }

    /// Repacked into memory of its own.
    pub fn matrix(&self) -> Result<GgufMatrix> {
        let mut out = crate::quant::PageVec::<u8>::zeroed(self.repacked_bytes());
        self.repack(&mut out);
        self.over(out.into())
    }

    /// The stored bytes (codes and scales), as `(address, length)`.
    pub fn mem_ranges(&self) -> [(usize, usize); 2] {
        [
            (self.packed.as_ptr() as usize, self.packed.len()),
            (self.scales.as_ptr() as usize, self.scales.len()),
        ]
    }
}

/// [`mxfp4_matrix`]'s weight as stored (nothing repacked yet).
pub(crate) fn mxfp4_source<'a>(files: &'a ModelFiles, full: &str, n_out: usize, n_in: usize) -> Result<Fp4Source<'a>> {
    let base = full.strip_suffix(".weight").unwrap_or(full);
    let (pn, sn) = (format!("{base}.weight_packed"), format!("{base}.weight_scale"));
    let pn = if files.has(&pn) { pn } else { full.to_string() };
    if !n_in.is_multiple_of(32) {
        bail!("{pn}: MXFP4 rows of {n_in} are not whole blocks of 32");
    }
    let (pi, si) = (
        files.info(&pn).context("MXFP4 packed weight")?,
        files.info(&sn).context(sn.clone())?,
    );
    if pi.shape != [n_out, n_in / 2] || si.shape != [n_out, n_in / 32] || pi.dtype != "U8" {
        bail!("{pn}: MXFP4 shapes {:?} / {:?} for [{n_out}, {n_in}]", pi.shape, si.shape);
    }
    let (packed, scales) = (files.bytes(&pn)?, files.bytes(&sn)?);
    files.note_use(&pn, true, false);
    files.note_use(&sn, true, false);
    Ok(Fp4Source {
        nvfp4: None,
        packed,
        scales,
        n_out,
        n_in,
    })
}

/// Repack a matrix block by block (P bytes of codes and S bytes of scales
/// per B-byte block). Large matrices use the pool. A routed expert loaded
/// inside a pool task stays on the thread loading it.
fn fp4_blocks<const P: usize, const S: usize, const B: usize>(
    packed: &[u8],
    sc: &[u8],
    out: &mut [u8],
    pack: impl Fn(&[u8; P], &[u8; S], &mut [u8; B]) + Sync,
) {
    let codes = packed.as_chunks::<P>().0;
    let scales = sc.as_chunks::<S>().0;
    let blocks = out.as_chunks_mut::<B>().0;
    let fill = |start: usize, dst: &mut [[u8; B]]| {
        for ((o, p), s) in dst.iter_mut().zip(&codes[start..]).zip(&scales[start..]) {
            pack(p, s, o);
        }
    };
    let n = blocks.len();
    if n * B < 1 << 20 {
        return fill(0, blocks);
    }
    const CHUNK: usize = 8192;
    let d = blocks.as_mut_ptr() as usize;
    crate::pool::run(n.div_ceil(CHUNK), &|i| {
        let start = i * CHUNK;
        // SAFETY: this job alone writes these blocks, inside `out` for the duration of `run`.
        let dst = unsafe { std::slice::from_raw_parts_mut((d as *mut [u8; B]).add(start), CHUNK.min(n - start)) };
        fill(start, dst);
    });
}

/// Split the 2N bytes holding adjacent E2M1 pairs into ggml's 2N bytes
/// holding the first half in the low nibbles and the second half in the
/// high ones. The two codes from each input byte stay adjacent in memory.
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn fp4_codes<const N: usize>(p: &[u8], out: &mut [u8]) {
    for i in 0..N {
        out[2 * i] = (p[i] & 15) | (p[N + i] << 4);
        out[2 * i + 1] = (p[i] >> 4) | (p[N + i] & 0xf0);
    }
}

/// MXFP4 codes (`packed`, two a byte, value `2i` in the low nibble of byte `i`) and their E8M0
/// scales (`sc`, one per 32) into ggml's MXFP4 blocks (`out`, 17 bytes a block).
pub(crate) fn mxfp4_repack(packed: &[u8], sc: &[u8], out: &mut [u8]) {
    fp4_blocks::<16, 1, 17>(packed, sc, out, |p, s, o| {
        o[0] = s[0];
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        fp4_codes::<8>(p, &mut o[1..]);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // SAFETY: the two halves of p hold eight bytes each and the
            // 16-byte result fits immediately after the scale.
            unsafe {
                let a = vld1_u8(p.as_ptr());
                let b = vld1_u8(p.as_ptr().add(8));
                let lo = vorr_u8(vand_u8(a, vdup_n_u8(15)), vshl_n_u8::<4>(b));
                let hi = vorr_u8(vand_u8(b, vdup_n_u8(240)), vshr_n_u8::<4>(a));
                vst1q_u8(o.as_mut_ptr().add(1), vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi)));
            }
        }
    });
}

/// Whether `full` is an NVFP4 weight: compressed-tensors' (`.weight_packed`) or ModelOpt's (a
/// U8 `.weight` beside `.weight_scale_2`).
pub(crate) fn is_nvfp4(files: &ModelFiles, full: &str) -> bool {
    let Some(base) = full.strip_suffix(".weight") else { return false };
    files.has(&format!("{base}.weight_packed"))
        || (files.has(&format!("{base}.weight_scale_2")) && files.info(full).is_some_and(|i| i.dtype == "U8"))
}

/// An NVFP4 weight (`[n_out, n_in / 2]` E2M1 pairs, low nibble first; `.weight_scale`: an E4M3
/// scale per 16) with its tensor-wide scale, repacked into ggml's NVFP4 blocks: compressed-tensors
/// stores the pairs as `.weight_packed` and a divisor as `.weight_global_scale`, ModelOpt the
/// pairs as `.weight` and a factor as `.weight_scale_2`.
///
/// # Safety
/// A saved copy borrows its blocks in place. Keep `files` alive as long as the matrix.
unsafe fn nvfp4_matrix(files: &ModelFiles, full: &str, n_out: usize, n_in: usize) -> Result<GgufMatrix> {
    if files.metadata("oxinfer_nvfp4") == Some("ggml") {
        let info = files.info(full).with_context(|| format!("missing tensor {full}"))?;
        if info.dtype != "U8" || !n_in.is_multiple_of(64) || info.shape != [n_out, n_in / 64, 36] {
            bail!(
                "{full}: expected NVFP4 blocks for [{n_out}, {n_in}], got {} {:?}",
                info.dtype,
                info.shape
            );
        }
        let scale = format!("{full}_scale_2");
        let f = files.bytes(&scale)?;
        if !files.info(&scale).is_some_and(|t| t.dtype == "F32") || f.len() != 4 || !f.as_ptr().cast::<f32>().is_aligned() {
            bail!("{scale}: expected one aligned F32 NVFP4 scale");
        }
        // SAFETY: the factor holds one aligned float and the caller bounds
        // both borrows by the lifetime of the checkpoint.
        let data = unsafe { crate::quant::QBuf::borrowed(files.bytes(full)?) };
        let factor = unsafe { crate::quant::QBuf::borrowed(std::slice::from_raw_parts(f.as_ptr().cast::<f32>(), 1)) };
        return nvfp4_with_scale(data, factor, n_out, n_in);
    }
    let source = nvfp4_source(files, full, n_out, n_in)?;
    #[cfg(target_os = "macos")]
    if source.packed.len() >= 1 << 20 {
        crate::stream::advise_repack(files, &source.mem_ranges());
    }
    source.matrix()
}

/// [`nvfp4_matrix`]'s weight as stored (nothing repacked yet).
pub(crate) fn nvfp4_source<'a>(files: &'a ModelFiles, full: &str, n_out: usize, n_in: usize) -> Result<Fp4Source<'a>> {
    let base = full.strip_suffix(".weight").unwrap_or(full);
    let ct = files.has(&format!("{base}.weight_packed"));
    let (pn, sn, gn) = if ct {
        (
            format!("{base}.weight_packed"),
            format!("{base}.weight_scale"),
            format!("{base}.weight_global_scale"),
        )
    } else {
        (full.to_string(), format!("{base}.weight_scale"), format!("{base}.weight_scale_2"))
    };
    if !n_in.is_multiple_of(64) {
        bail!("{pn}: NVFP4 rows of {n_in} are not whole blocks of 64");
    }
    let (pi, si) = (
        files.info(&pn).context("NVFP4 packed weight")?,
        files.info(&sn).context(sn.clone())?,
    );
    if pi.shape != [n_out, n_in / 2] || si.shape != [n_out, n_in / 16] || si.dtype != "F8_E4M3" {
        bail!("{pn}: NVFP4 shapes {:?} / {:?} for [{n_out}, {n_in}]", pi.shape, si.shape);
    }
    let g = files.f32(&gn)?.first().copied().context("NVFP4 global scale")?;
    let factor = if ct { 1.0 / g } else { g };
    let (packed, scales) = (files.bytes(&pn)?, files.bytes(&sn)?);
    files.note_use(&pn, true, false);
    files.note_use(&sn, true, false);
    files.note_use(&gn, true, false);
    Ok(Fp4Source {
        nvfp4: Some(factor),
        packed,
        scales,
        n_out,
        n_in,
    })
}

/// NVFP4 values (`packed`: `[n_out, n_in / 2]` E2M1 pairs, low nibble first; `sc`: `[n_out,
/// n_in / 16]` E4M3 scales) times `factor`, repacked into ggml's NVFP4 blocks of 64.
pub(crate) fn nvfp4_blocks(packed: &[u8], sc: &[u8], factor: f32, n_out: usize, n_in: usize) -> Result<GgufMatrix> {
    if !n_in.is_multiple_of(64) || packed.len() != n_out * n_in / 2 || sc.len() != n_out * n_in / 16 {
        bail!("NVFP4 [{n_out}, {n_in}]: {} value bytes and {} scales", packed.len(), sc.len());
    }
    let mut out = crate::quant::PageVec::<u8>::zeroed(n_out * n_in / 64 * 36);
    nvfp4_repack(packed, sc, &mut out);
    nvfp4_with_factor(out.into(), factor, n_out, n_in)
}

/// NVFP4 codes (`packed`: E2M1 pairs, low nibble first) and scales
/// (`sc`: E4M3, one per 16 values) into ggml's NVFP4 blocks of 64.
pub(crate) fn nvfp4_repack(packed: &[u8], sc: &[u8], out: &mut [u8]) {
    fp4_blocks::<32, 4, 36>(packed, sc, out, |p, s, o| {
        o[..4].copy_from_slice(&s.map(|x| x & 0x7f));
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        for i in 0..4 {
            fp4_codes::<4>(&p[8 * i..], &mut o[4 + 8 * i..]);
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // Unzip the four groups of eight bytes into two vectors of
            // four-byte halves, then interleave the low and high codes.
            // SAFETY: the fixed arrays hold 32 input bytes and 32 bytes
            // after o's four scales. The byte loads need no alignment.
            unsafe {
                let x = vreinterpretq_u32_u8(vld1q_u8(p.as_ptr()));
                let y = vreinterpretq_u32_u8(vld1q_u8(p.as_ptr().add(16)));
                let a = vreinterpretq_u8_u32(vuzp1q_u32(x, y));
                let b = vreinterpretq_u8_u32(vuzp2q_u32(x, y));
                let lo = vorrq_u8(vandq_u8(a, vdupq_n_u8(15)), vshlq_n_u8::<4>(b));
                let hi = vorrq_u8(vandq_u8(b, vdupq_n_u8(240)), vshrq_n_u8::<4>(a));
                vst1q_u8(o.as_mut_ptr().add(4), vzip1q_u8(lo, hi));
                vst1q_u8(o.as_mut_ptr().add(20), vzip2q_u8(lo, hi));
            }
        }
    });
}

/// ggml NVFP4 blocks (`data`) of a `[n_out, n_in]` matrix with its tensor-wide `factor`.
pub(crate) fn nvfp4_with_factor(data: crate::quant::QBuf<u8>, factor: f32, n_out: usize, n_in: usize) -> Result<GgufMatrix> {
    let mut g = crate::quant::PageVec::<f32>::zeroed(1);
    g[0] = factor;
    nvfp4_with_scale(data, g.into(), n_out, n_in)
}

fn nvfp4_with_scale(data: crate::quant::QBuf<u8>, scale: crate::quant::QBuf<f32>, n_out: usize, n_in: usize) -> Result<GgufMatrix> {
    let mut m = GgufMatrix::new(crate::ggml::GgmlType::NVFP4, data, n_out, n_in)?;
    m.block_scales = Some(crate::ggml::BlockScales {
        s: scale,
        e8m0: None,
        rows: n_out,
        cols: n_in,
    });
    Ok(m)
}

/// The experts of a fused `[n_exp, n_out, n_in]` tensor (MoE `gate_up_proj` / `down_proj`), one
/// linear layer each. Every expert is a contiguous block of rows, so quantizing the experts one by
/// one gives the same bytes as quantizing the tensor whole (as `--save-quantized` writes it, with
/// shape `[n_exp, n_out * n_in]`); pre-quantized experts are borrowed views of the stored matrix.
pub fn load_lin_experts<'a>(files: &'a ModelFiles, full: &str, n_exp: usize, n_out: usize, n_in: usize, q: Quant) -> Result<Vec<Lin<'a>>> {
    files.note_use(full, true, false);
    if files.metadata("oxinfer_qwen4_mlx") == Some("1") {
        let name = format!("{full}.q5_1");
        if let Some(info) = files.info(&name) {
            if info.dtype != "U8" || !n_in.is_multiple_of(32) || info.shape != [n_exp, n_out, n_in / 32, 24] || info.start == info.end {
                bail!("{name}: expected Q5_1 experts [{n_exp}, {n_out}, {n_in}]");
            }
            let blocks = files.bytes(&name)?;
            return blocks
                .chunks(blocks.len() / n_exp)
                .map(|data| Lin::from_gguf(GgmlType::Q5_1, data, n_out, n_in))
                .collect();
        }
    }
    // (Each expert's rows are whole groups of four when the tensor's are: `n_out` is a multiple
    // of four, so the interleaved tensor is the experts' interleaved matrices one after another.)
    let groups = n_out.is_multiple_of(4);
    if let Some(g) = files.ggml_cpu(full, if groups { n_exp * n_out } else { 1 }, n_in) {
        let (kind, bytes, x4) = g?;
        if !bytes.len().is_multiple_of(n_exp) {
            bail!("tensor {full}: {} bytes for {n_exp} experts", bytes.len());
        }
        return bytes
            .chunks(bytes.len() / n_exp)
            .map(|b| {
                if x4 {
                    // SAFETY: Lin<'a> cannot outlive `bytes`.
                    Ok(Lin::gguf(unsafe { GgufMatrix::borrowed_interleaved(kind, b, n_out, n_in)? }))
                } else {
                    Lin::from_gguf(kind, b, n_out, n_in).with_context(|| format!("tensor {full}"))
                }
            })
            .collect();
    }
    let (rows, bpr) = (n_out, n_in / crate::quant::QBLOCK);
    // SAFETY: the stored matrix borrows `files` for 'a (zero-copy), and so do its per-expert views.
    if let Some(st) = unsafe { files.quantized(full, n_exp, n_out * n_in)? } {
        if let Stored::Q4(m) = &st
            && m.offsets.as_ref().is_some_and(|o| !n_in.is_multiple_of(o.group))
        {
            bail!("{full}: affine groups cross expert rows");
        }
        fn view<T: Copy>(s: &[T], e: usize, n: usize) -> crate::quant::QBuf<T> {
            unsafe { crate::quant::QBuf::borrowed(&s[e * n..(e + 1) * n]) }
        }
        return Ok((0..n_exp)
            .map(|e| match &st {
                Stored::Q8(m) => Lin::q8(QMatrix {
                    q: view(&m.q, e, rows * n_in),
                    scales: view(&m.scales, e, rows * bpr),
                    n_out,
                    n_in,
                }),
                Stored::Q4(m) => Lin::q4(Q4Matrix {
                    q: view(&m.q, e, rows * n_in / 2),
                    scales: view(&m.scales, e, rows * bpr),
                    n_out,
                    n_in,
                    offsets: m.offsets.as_ref().map(|o| crate::quant::Offsets {
                        group: o.group,
                        v: view(&o.v, e, rows * n_in / o.group),
                    }),
                }),
            })
            .collect());
    }
    // MLX 4-bit: repacked as affine Q4 per expert. MLX 5-bit maps to Q5_1.
    // Other widths dequantize to bf16 below.
    if let Some(v) = files.mlx_q4_experts(full, n_exp, n_out, n_in)? {
        return Ok(v.into_iter().map(Lin::q4).collect());
    }
    if let Some(v) = files.mlx_q5_experts(full, n_exp, n_out, n_in)? {
        return Ok(v.into_iter().map(Lin::gguf).collect());
    }
    let info = files.info(full).with_context(|| format!("missing tensor {full}"))?;
    // `[n_exp * n_out, n_in]` is the same memory: a fused projection (gate rows, then up rows)
    // taken as its `n_exp` parts.
    if info.shape != [n_exp, n_out, n_in] && info.shape != [n_exp * n_out, n_in] {
        bail!("tensor {full} has shape {:?}, expected [{n_exp}, {n_out}, {n_in}]", info.shape);
    }
    // The GPTQ recipe intentionally leaves sensitive layers in floating point.
    let q = if files.is_gptq() { Quant::Bf16 } else { q };
    if let Some((kind, bytes)) = planned_float(files, full, q)? {
        if n_exp == 0 || bytes.is_empty() || !bytes.len().is_multiple_of(n_exp) {
            bail!("{full}: invalid float expert stack");
        }
        return bytes
            .chunks_exact(bytes.len() / n_exp)
            .map(|b| Lin::from_gguf(kind, b, n_out, n_in))
            .collect();
    }
    let w = files.bf16(full)?;
    if let Some(k) = q.kind() {
        files.mark_quant(full, k);
    }
    let q = if files.defer_quantization && info.dtype == "BF16" && info.mlx.is_none() {
        Quant::Bf16
    } else {
        q
    };
    Ok(w.chunks(n_out * n_in)
        .map(|w| match q {
            Quant::Bf16 => Lin::bf16(w),
            Quant::Q8 => Lin::q8(quantize_bf16(w, n_out, n_in)),
            Quant::Q4 => Lin::q4(quantize_q4(w, n_out, n_in)),
        })
        .collect())
}

/// A weight's device copy ([`Lin`]): sent up the first time it is asked for and kept, as a
/// `OnceLock` would, until [`Self::reset`] frees it (a split between host and device whose
/// layer went to the host: the copy held the card's memory for the model's life). The first
/// of two threads uploading at once keeps its copy, the other's is freed.
#[derive(Default)]
pub(crate) struct DevSlot(std::sync::atomic::AtomicPtr<Option<crate::gpu::DeviceWeight>>);

impl DevSlot {
    /// The copy, once asked for (`Some(None)`: the device took none).
    pub(crate) fn get(&self) -> Option<&Option<crate::gpu::DeviceWeight>> {
        let p = self.0.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: a non-null pointer is a box this slot owns, freed only by `reset` (whose
        // caller holds no reference from here) or drop.
        (!p.is_null()).then(|| unsafe { &*p })
    }

    /// The copy, `w` when the slot had none (else `w` is dropped).
    pub(crate) fn get_or_init(&self, w: Option<crate::gpu::DeviceWeight>) -> &Option<crate::gpu::DeviceWeight> {
        use std::sync::atomic::Ordering;
        let b = Box::into_raw(Box::new(w));
        match self
            .0
            .compare_exchange(std::ptr::null_mut(), b, Ordering::AcqRel, Ordering::Acquire)
        {
            // SAFETY: as in `get`.
            Ok(_) => unsafe { &*b },
            Err(cur) => {
                // SAFETY: `b` was never shared.
                drop(unsafe { Box::from_raw(b) });
                // SAFETY: as in `get`.
                unsafe { &*cur }
            }
        }
    }

    /// Frees the copy (the next ask sends the weight up again): whether there was one.
    ///
    /// # Safety
    ///
    /// No reference [`Self::get`] or [`Self::get_or_init`] gave may be in use, nor anything
    /// made from it that reads the device memory (a decode plan built on it).
    pub(crate) unsafe fn reset(&self) -> bool {
        let p = self.0.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::AcqRel);
        if p.is_null() {
            return false;
        }
        // SAFETY: the slot owned it; the caller holds no reference to it.
        let w = unsafe { Box::from_raw(p) };
        w.is_some()
    }
}

impl Drop for DevSlot {
    fn drop(&mut self) {
        // SAFETY: `&mut self`: no reference from the slot is alive.
        unsafe { self.reset() };
    }
}

/// A linear layer's weight `[n_out, n_in]`: bf16 (borrowed from the checkpoint or owned) or
/// quantized, plus lazily created device-side state when an accelerator backend is active.
pub struct Lin<'a> {
    pub w: Weight<'a>,
    dev: DevSlot,
    /// Device state is created per call and dropped right after (see `set_transient_device`).
    transient: std::sync::atomic::AtomicBool,
    /// A runtime LoRA update added to the output while its adapter is switched on.
    lora: Option<Box<crate::lora::LoraDelta>>,
    /// The weight is stored Hadamard-folded: its input goes through this transform first (on the
    /// CPU, in [`linear_multi`]; such a weight gets no device state).
    pub(crate) fold: Option<std::sync::Arc<crate::hadamard::Fold>>,
}

#[non_exhaustive]
pub enum Weight<'a> {
    /// Borrowed for 'a (see `Lin::bf16`) or owned (`Lin::bf16_owned`).
    Bf16(crate::quant::QBuf<u16>, std::marker::PhantomData<&'a [u16]>),
    Q8(QMatrix),
    Q4(Q4Matrix),
    /// A llama.cpp block format (GGUF checkpoints), any `GgmlType`.
    Gguf(GgufMatrix),
}

impl<'a> Lin<'a> {
    /// Whether the host decode kernel for this weight can use Q8_K activations.
    pub(crate) fn decode_q8k(&self) -> bool {
        matches!(&self.w, Weight::Gguf(m) if crate::kernels::QMat::q8k(m))
    }

    /// A Q8 layer over the bytes of this int8 layer with one scale per row (ComfyUI's int8,
    /// `GgufMatrix::i8`): the row's scale repeated per block of 32, the same input transform.
    /// The bytes are borrowed: the result must not outlive this layer. None for other weights.
    pub(crate) fn q8_view_of_i8(&self) -> Option<Lin<'a>> {
        let Weight::Gguf(m) = &self.w else { return None };
        if m.kind != crate::ggml::GgmlType::I8 || !m.n_in.is_multiple_of(crate::quant::QBLOCK) || self.lora.is_some() {
            return None;
        }
        let b = m.block_scales.as_ref()?;
        if b.s.len() != 1 && b.s.len() != m.n_out {
            return None;
        }
        let bpr = m.n_in / crate::quant::QBLOCK;
        let mut sc = crate::quant::PageVec::<f32>::zeroed(m.n_out * bpr);
        for (r, c) in sc.chunks_mut(bpr).enumerate() {
            c.fill(if b.s.len() == 1 { b.s[0] } else { b.s[r] });
        }
        // SAFETY: i8 and u8 share a layout; the caller keeps this layer (and its bytes) alive
        // while the view lives.
        let q: &'a [i8] = unsafe { std::slice::from_raw_parts(m.data.as_ptr() as *const i8, m.n_out * m.n_in) };
        let mut l = Lin::q8(crate::quant::QMatrix {
            q: unsafe { crate::quant::QBuf::borrowed(q) },
            scales: sc.into(),
            n_out: m.n_out,
            n_in: m.n_in,
        });
        l.fold = self.fold.clone();
        Some(l)
    }

    pub fn bf16(w: &'a [u16]) -> Self {
        // SAFETY: the PhantomData ties the borrow to 'a, so `w` outlives this Lin.
        Self {
            w: Weight::Bf16(unsafe { crate::quant::QBuf::borrowed(w) }, std::marker::PhantomData),
            dev: DevSlot::default(),
            transient: std::sync::atomic::AtomicBool::new(false),
            lora: None,
            fold: None,
        }
    }
    /// bf16 weights converted or reordered at load time (e.g. from fp16 checkpoints).
    pub fn bf16_owned(w: crate::quant::PageVec<u16>) -> Self {
        Self {
            w: Weight::Bf16(w.into(), std::marker::PhantomData),
            dev: DevSlot::default(),
            transient: std::sync::atomic::AtomicBool::new(false),
            lora: None,
            fold: None,
        }
    }
    pub fn q8(m: QMatrix) -> Self {
        Self {
            w: Weight::Q8(m),
            dev: DevSlot::default(),
            transient: std::sync::atomic::AtomicBool::new(false),
            lora: None,
            fold: None,
        }
    }
    pub fn q4(m: Q4Matrix) -> Self {
        Self {
            w: Weight::Q4(m),
            dev: DevSlot::default(),
            transient: std::sync::atomic::AtomicBool::new(false),
            lora: None,
            fold: None,
        }
    }
    /// A GGUF weight (`GgufMatrix::borrowed` keeps it zero-copy over a mapped file).
    pub fn gguf(m: GgufMatrix) -> Self {
        Self {
            w: Weight::Gguf(m),
            dev: DevSlot::default(),
            transient: std::sync::atomic::AtomicBool::new(false),
            lora: None,
            fold: None,
        }
    }
    /// A GGUF tensor's raw bytes (`n_out` rows of `n_in` elements of `kind`), borrowed for 'a.
    /// BF16 becomes a plain bf16 weight (GPU-capable, bf16 kernels); everything else a `GgufMatrix`.
    pub fn from_gguf(kind: GgmlType, bytes: &'a [u8], n_out: usize, n_in: usize) -> Result<Self> {
        if kind == GgmlType::BF16 && bytes.len() == n_out * n_in * 2 && (bytes.as_ptr() as usize).is_multiple_of(2) {
            // SAFETY: length and alignment checked; any bit pattern is a valid u16.
            return Ok(Self::bf16(unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const u16, n_out * n_in)
            }));
        }
        // SAFETY: Lin<'a> cannot outlive `bytes`.
        Ok(Self::gguf(unsafe { GgufMatrix::borrowed(kind, bytes, n_out, n_in)? }))
    }
    pub fn bytes(&self) -> usize {
        self.as_ref().bytes()
    }
    /// [`Self::bytes`] when the model keeps a device copy of this weight (sent up once, kept
    /// for the model's life), else 0.
    pub(crate) fn resident_bytes(&self) -> usize {
        if self.dev.get().is_some_and(Option::is_some) {
            self.bytes()
        } else {
            0
        }
    }
    /// Install a precomputed upload just as the ordinary lazy upload would.
    /// An existing copy always wins.
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    pub(crate) fn preload_device(&self, weight: crate::gpu::DeviceWeight) {
        self.dev.get_or_init(Some(weight));
    }
    /// Frees the device copy of this weight (a split between host and device whose layer
    /// went to the host, [`crate::gpu::decode::hybrid_build`]): the next ask sends it up
    /// again. Whether there was one.
    ///
    /// # Safety
    ///
    /// No reference [`Self::device_weight`] (or its kin) gave may be in use, nor a decode
    /// plan built on it.
    pub(crate) unsafe fn release_device(&self) -> bool {
        // SAFETY: the caller's.
        unsafe { self.dev.reset() }
    }
    /// The memory this weight reads, as `(address, length)` spans (for weight streaming).
    pub fn mem_ranges(&self) -> Vec<(usize, usize)> {
        fn span<T>(v: &[T]) -> (usize, usize) {
            (v.as_ptr() as usize, std::mem::size_of_val(v))
        }
        match &self.w {
            Weight::Bf16(w, _) => vec![span(&w[..])],
            Weight::Q8(m) => vec![span(&m.q[..]), span(&m.scales[..])],
            Weight::Q4(m) => {
                let mut v = vec![span(&m.q[..]), span(&m.scales[..])];
                v.extend(m.offsets.as_ref().map(|o| span(&o.v[..])));
                v
            }
            Weight::Gguf(m) => {
                let mut v = vec![span(&m.data[..])];
                v.extend(
                    m.block_scales
                        .as_ref()
                        .map(|b| b.e8m0.as_ref().map_or(span(&b.s[..]), |e| span(&e[..]))),
                );
                v
            }
        }
    }
    pub fn as_ref(&self) -> crate::gpu::WeightRef<'_> {
        match &self.w {
            Weight::Bf16(w, _) => crate::gpu::WeightRef::Bf16(w),
            Weight::Q8(m) => crate::gpu::WeightRef::Q8(m),
            Weight::Q4(m) => crate::gpu::WeightRef::Q4(m),
            Weight::Gguf(m) => crate::gpu::WeightRef::Gguf(m),
        }
    }
    /// The weight on the device, sent there the first time. A weight the device took no copy
    /// of is None for good, but for want of memory
    /// ([`crate::gpu::decode::alloc_failed_pending`]: another process, or other sessions,
    /// held the card): that one is sent again the next time it is asked for, so that a model
    /// loaded beside a full card goes to the device when there is room. (The None was kept:
    /// the model decoded on the host for its life.)
    fn dev_or_upload(&self, be: &dyn crate::gpu::Backend, n_out: usize, n_in: usize) -> Option<&crate::gpu::DeviceWeight> {
        if let Some(d) = self.dev.get() {
            return d.as_ref();
        }
        if crate::gpu::decode::upload_held() {
            return None;
        }
        // (Only this failure is the device's memory's.)
        let _ = crate::gpu::decode::take_alloc_failed();
        match be.upload(&self.as_ref(), n_out, n_in) {
            None if crate::gpu::decode::alloc_failed_pending() => {
                crate::gpu::decode::hold_uploads(crate::gpu::decode::take_alloc_failed().unwrap_or(0));
                None
            }
            // (Two threads at once: the first one's stays, the other's is freed.)
            w => self.dev.get_or_init(w).as_ref(),
        }
    }
    /// Device-side state for this layer on the active accelerator, whatever the op size (callers
    /// that bypass `Backend::wants`, such as convolutions, decide for themselves).
    pub(crate) fn device_weight(&self, n_out: usize, n_in: usize) -> Option<&crate::gpu::DeviceWeight> {
        if self.fold.is_some() {
            return None;
        }
        let be = crate::gpu::active()?;
        self.dev_or_upload(be, n_out, n_in)
    }
    /// [`Self::device_weight`] for a Hadamard-folded weight too: for callers that transform the
    /// input themselves (whole-pass device plans).
    pub(crate) fn device_weight_unfolded(&self, n_out: usize, n_in: usize) -> Option<&crate::gpu::DeviceWeight> {
        let be = crate::gpu::active()?;
        self.dev_or_upload(be, n_out, n_in)
    }
    /// Device-side state for this layer if the active accelerator wants the op at this size.
    fn device_state(&self, n_out: usize, n_in: usize, t: usize) -> Option<&crate::gpu::DeviceWeight> {
        let be = crate::gpu::active()?;
        if self.fold.is_some() || !be.wants(n_out, n_in, crate::gpu::asked_rows(t)) {
            return None;
        }
        self.dev_or_upload(be, n_out, n_in)
    }
    /// Don't keep device-side state between calls: an accelerator mapping of streamed weights
    /// (Metal wraps them in place) keeps their pages from leaving the page cache while it lives.
    pub fn set_transient_device(&self, on: bool) {
        self.transient.store(on, std::sync::atomic::Ordering::Relaxed);
    }
    pub(crate) fn is_transient(&self) -> bool {
        self.transient.load(std::sync::atomic::Ordering::Relaxed)
    }
    /// Rows `rows` of the matrix (`n_in` wide) as f32 into `out` (`[rows.len(), n_in]`); false,
    /// with `out` untouched, for a Hadamard-folded weight (whose rows are in another basis).
    pub fn rows(&self, rows: &[u32], n_in: usize, out: &mut [f32]) -> bool {
        if self.fold.is_some() {
            return false;
        }
        for (&r, o) in rows.iter().zip(out.chunks_exact_mut(n_in)) {
            let r = r as usize;
            match &self.w {
                Weight::Bf16(w, _) => bf16_to_f32_slice(&w[r * n_in..(r + 1) * n_in], o),
                Weight::Q8(m) => crate::quant::dequantize_rows(m, r, r + 1, o),
                Weight::Q4(m) => crate::quant::dequantize_rows_q4(m, r, r + 1, o),
                Weight::Gguf(m) => m.dequantize_rows(r, r + 1, o),
            }
        }
        true
    }
    /// The runtime LoRA updates (chained), on or off (GPU plans read their strength per step).
    pub(crate) fn lora_delta(&self) -> Option<&crate::lora::LoraDelta> {
        self.lora.as_deref()
    }
    /// Attaches (or with None removes) a runtime LoRA update (see `crate::lora`).
    pub fn set_lora(&mut self, d: Option<Box<crate::lora::LoraDelta>>) {
        self.lora = d;
    }
    /// Adds a runtime LoRA update after any already attached (several adapters on one layer).
    pub fn add_lora(&mut self, d: Box<crate::lora::LoraDelta>) {
        match &mut self.lora {
            Some(l) => l.push(d),
            None => self.lora = Some(d),
        }
    }
    /// Merges LoRA update `d` (at its current strength) into the weight: the matrix is decoded
    /// to f32, updated, and stored again in its float format (bf16, or a GGUF f32 / f16 / bf16
    /// tensor; other GGUF float kinds as bf16), or quantized again: Q8 / Q4 weights in their
    /// format, GGUF blocks in their own type with [`crate::ggml_quant`] (the same memory), as Q8
    /// for the few block types without a quantizer (IQ1, NVFP4, FP8). False, with the weight
    /// untouched, for a Hadamard-folded weight (whose rows are in another
    /// basis): the update then stays a runtime one.
    pub fn merge_lora(&mut self, d: &crate::lora::LoraDelta) -> Result<bool> {
        let (n_out, n_in) = d.shape();
        if self.fold.is_some() {
            return Ok(false);
        }
        let mut w = vec![0f32; n_out * n_in];
        let rows: Vec<u32> = (0..n_out as u32).collect();
        if !self.rows(&rows, n_in, &mut w) {
            return Ok(false);
        }
        d.merge_into(&mut w);
        let to_bf16 = |w: &[f32]| {
            let mut v = crate::quant::PageVec::<u16>::zeroed(w.len());
            for (o, &x) in v.iter_mut().zip(w) {
                *o = half::bf16::from_f32(x).to_bits();
            }
            Weight::Bf16(v.into(), std::marker::PhantomData)
        };
        self.w = match &self.w {
            Weight::Bf16(..) => to_bf16(&w),
            Weight::Q8(_) => Weight::Q8(crate::quant::quantize_f32(&w, n_out, n_in)),
            Weight::Q4(_) => Weight::Q4(crate::quant::quantize_q4_f32(&w, n_out, n_in)),
            Weight::Gguf(m) if m.kind == GgmlType::F32 => {
                let mut v = crate::quant::PageVec::<u8>::zeroed(w.len() * 4);
                for (o, x) in v.as_chunks_mut::<4>().0.iter_mut().zip(&w) {
                    *o = x.to_le_bytes();
                }
                Weight::Gguf(GgufMatrix::new(GgmlType::F32, v.into(), n_out, n_in)?)
            }
            Weight::Gguf(m) if m.kind == GgmlType::F16 => {
                let mut v = crate::quant::PageVec::<u8>::zeroed(w.len() * 2);
                for (o, &x) in v.as_chunks_mut::<2>().0.iter_mut().zip(&w) {
                    *o = half::f16::from_f32(x).to_le_bytes();
                }
                Weight::Gguf(GgufMatrix::new(GgmlType::F16, v.into(), n_out, n_in)?)
            }
            Weight::Gguf(m) if m.kind.is_float() => to_bf16(&w),
            // A block format with a quantizer: back to the same format (no importance matrix
            // here: llama.cpp's deterministic paths, least squares where those are crude).
            Weight::Gguf(m) if m.block_scales.is_none() && crate::ggml_quant::can_quantize(m.kind) => {
                let mut v = crate::quant::PageVec::<u8>::zeroed(n_out * m.kind.row_bytes(n_in));
                crate::ggml_quant::quantize_matrix_into(m.kind, &w, n_in, None, crate::ggml_quant::Fit::Best, &mut v);
                Weight::Gguf(GgufMatrix::new(m.kind, v.into(), n_out, n_in)?)
            }
            Weight::Gguf(_) => Weight::Q8(crate::quant::quantize_f32(&w, n_out, n_in)),
        };
        self.dev = DevSlot::default();
        Ok(true)
    }
    /// The runtime LoRA update attached, on or off (accelerator engines copy it).
    pub fn has_lora(&self) -> bool {
        self.lora.is_some()
    }
    /// The LoRA update when its adapter is switched on.
    #[inline]
    pub(crate) fn active_lora(&self) -> Option<&crate::lora::LoraDelta> {
        self.lora.as_deref().filter(|d| d.is_active())
    }
}

/// Fused matmuls over one shared input (any mix of storage formats), plus the update of any
/// active runtime LoRA (after the base matmul).
pub(crate) fn linear_multi(jobs: &mut [(&Lin, usize, &mut [f32])], n_in: usize, x: &[f32], t: usize) {
    if jobs.is_empty() {
        return;
    }
    if jobs.iter().any(|(l, _, _)| l.fold.is_some()) {
        linear_multi_folded(jobs, n_in, x, t);
    } else {
        linear_multi_base(jobs, n_in, x, t);
        linear_updates(jobs, x, t);
    }
}

fn linear_updates(jobs: &mut [(&Lin, usize, &mut [f32])], x: &[f32], t: usize) {
    for (l, _, y) in jobs.iter_mut() {
        if let Some(d) = l.active_lora() {
            d.apply(x, t, y);
        }
    }
}

/// [`linear_multi`], then `post` over the outputs (see [`crate::kernels::Post`]): inside the
/// matmul's own pool jobs when every job runs on the CPU kernels of bf16 weights (a decode step:
/// no serial pass over the outputs after the matmul), else after it.
pub(crate) fn linear_multi_post(jobs: &mut [(&Lin, usize, &mut [f32])], n_in: usize, x: &[f32], t: usize, post: Post) {
    let on_cpu = |l: &Lin, n: usize| match crate::gpu::active() {
        None => true,
        Some(b) if l.is_transient() => l.fold.is_some() || !b.wants_transient(n, n_in, crate::gpu::asked_rows(t)),
        Some(_) => l.device_state(n, n_in, t).is_none(),
    };
    if jobs
        .iter()
        .all(|(l, n, _)| matches!(l.w, Weight::Bf16(..)) && l.fold.is_none() && l.active_lora().is_none() && on_cpu(l, *n))
    {
        let mut v: Vec<(&[u16], usize, &mut [f32])> = jobs
            .iter_mut()
            .map(|(l, n, y)| match &l.w {
                Weight::Bf16(w, _) => (&w[..], *n, &mut **y),
                _ => unreachable!(),
            })
            .collect();
        matmul_multi_post(&mut v, n_in, x, t, Some(post));
        return;
    }
    linear_multi(jobs, n_in, x, t);
    let mut ys: Vec<(usize, &mut [f32])> = jobs.iter_mut().map(|(_, n, y)| (*n, &mut **y)).collect();
    post_all(&mut ys, t, post);
}

/// [`linear_multi_base`] with Hadamard-folded weights among the jobs (see [`crate::hadamard`]):
/// the jobs of each transform share one transformed input. Adapters take the original input.
fn linear_multi_folded(jobs: &mut [(&Lin, usize, &mut [f32])], n_in: usize, x: &[f32], t: usize) {
    let key = |l: &Lin| l.fold.as_ref().map(std::sync::Arc::as_ptr);
    let mut keys: Vec<Option<*const crate::hadamard::Fold>> = Vec::new();
    for (l, _, _) in jobs.iter() {
        if !keys.contains(&key(l)) {
            keys.push(key(l));
        }
    }
    let mut xf = Vec::new();
    for k in keys {
        let mut sub: Vec<(&Lin, usize, &mut [f32])> = jobs
            .iter_mut()
            .filter(|(l, _, _)| key(l) == k)
            .map(|(l, n, y)| (*l, *n, &mut **y))
            .collect();
        match sub[0].0.fold.clone() {
            Some(f) => {
                #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
                if crate::gpu::active().is_some() && crate::cuda::lamq::dense_prompt(&mut sub, n_in, x, t, &f) {
                    continue;
                }
                xf.resize(t * n_in, 0f32);
                f.apply(&x[..t * n_in], n_in, &mut xf);
                linear_multi_lamq_device(&mut sub, n_in, &xf, t);
            }
            None => linear_multi_base(&mut sub, n_in, x, t),
        }
        linear_updates(&mut sub, x, t);
    }
}

/// The jobs of one Hadamard fold over its transformed input `xf`: LookAtMyQuant weights (whose
/// rotation is part of their format, see [`crate::lamq`]) on the accelerator when it wants the
/// op (prompt passes), everything else on the CPU.
fn linear_multi_lamq_device(jobs: &mut [(&Lin, usize, &mut [f32])], n_in: usize, xf: &[f32], t: usize) {
    let be = crate::gpu::active();
    let mut rest: Vec<(&Lin, usize, &mut [f32])> = Vec::with_capacity(jobs.len());
    let mut gpu: Vec<crate::gpu::Job> = Vec::new();
    let mut gpu_meta: Vec<(&Lin, usize)> = Vec::new();
    for (l, n, y) in jobs.iter_mut() {
        let dev = match (be, &l.w) {
            // This is only the base product. Even with an adapter, Metal can
            // multiply the packed weight by xf. The caller adds the LoRA
            // update once, from the original x, after the readback.
            (Some(b), Weight::Gguf(m)) if m.kind.is_lamq() && b.wants(*n, n_in, crate::gpu::asked_rows(t)) => {
                l.device_weight_unfolded(*n, n_in)
            }
            _ => None,
        };
        match dev {
            Some(dev) => {
                gpu.push(crate::gpu::Job {
                    w: l.as_ref(),
                    dev,
                    n_out: *n,
                    y,
                });
                gpu_meta.push((*l, *n));
            }
            None => rest.push((*l, *n, &mut **y)),
        }
    }
    if !gpu.is_empty() {
        let _timer = prof::start(Cat::Matmul);
        if !be.unwrap().matmul(xf, t, n_in, &mut gpu) {
            for (job, (l, n)) in gpu.into_iter().zip(gpu_meta) {
                rest.push((l, n, job.y));
            }
        }
    }
    if !rest.is_empty() {
        linear_multi_cpu(&mut rest, n_in, xf, t);
    }
}

fn linear_multi_base(jobs: &mut [(&Lin, usize, &mut [f32])], n_in: usize, x: &[f32], t: usize) {
    // Accelerator first (one submission for the whole batch); whatever it declines runs on the CPU.
    let mut rest: Vec<(&Lin, usize, &mut [f32])> = Vec::with_capacity(jobs.len());
    let be = crate::gpu::active();
    // Transient device state (streamed weights), released when this call returns.
    let owned: Vec<Option<crate::gpu::DeviceWeight>> = jobs
        .iter()
        .map(|(l, n, _)| match be {
            Some(b) if l.is_transient() && l.fold.is_none() && b.wants_transient(*n, n_in, crate::gpu::asked_rows(t)) => {
                b.upload(&l.as_ref(), *n, n_in)
            }
            _ => None,
        })
        .collect();
    let mut gpu: Vec<crate::gpu::Job> = Vec::with_capacity(jobs.len());
    let mut gpu_meta: Vec<(&Lin, usize)> = Vec::with_capacity(jobs.len());
    for ((l, n, y), own) in jobs.iter_mut().zip(&owned) {
        let dev = match own {
            Some(d) => Some(d),
            None if l.is_transient() => None,
            None => be.and_then(|_| l.device_state(*n, n_in, t)),
        };
        match dev {
            Some(dev) => {
                gpu.push(crate::gpu::Job {
                    w: l.as_ref(),
                    dev,
                    n_out: *n,
                    y,
                });
                gpu_meta.push((l, *n));
            }
            None => rest.push((l, *n, &mut **y)),
        }
    }
    if !gpu.is_empty() {
        let _timer = prof::start(Cat::Matmul);
        if !be.unwrap().matmul(x, t, n_in, &mut gpu) {
            // Backend failed at run time: run these on the CPU too.
            for (job, (l, n)) in gpu.into_iter().zip(gpu_meta) {
                rest.push((l, n, job.y));
            }
        }
    }
    if !rest.is_empty() {
        linear_multi_cpu(&mut rest, n_in, x, t);
    }
}

/// Matmuls of `t` rows (1 to 4; to the backend's `matvec_rows_max`) over one shared input on the accelerator's matrix-vector
/// kernels, whatever their size (see [`crate::gpu::Backend::matvec_rows`]): each job is `(W,
/// up, n_out, y)`, `y = W x`, or with `up` (same shape and format) `y = silu(W x) * (up x)`.
/// Returns false, with nothing written, when there is no accelerator or it cannot take every job
/// (the caller then runs them on the CPU). For a streamed weight without a
/// persistent copy on the card, device state lasts for this call only.
pub(crate) fn linear_rows_device(jobs: &mut [(&Lin, Option<&Lin>, usize, &mut [f32])], n_in: usize, x: &[f32], t: usize) -> bool {
    let Some(be) = crate::gpu::active() else {
        return false;
    };
    if jobs
        .iter()
        .any(|(l, u, _, _)| l.active_lora().is_some() || u.is_some_and(|u| u.active_lora().is_some()))
    {
        return false;
    }
    // A streamed Glimmer head can already have a device copy from the
    // decode plan, independent of the streamer's mapped pages.
    fn needs_upload(w: &Lin) -> bool {
        w.is_transient() && w.resident_bytes() == 0
    }
    let owned: Vec<[Option<crate::gpu::DeviceWeight>; 2]> = jobs
        .iter()
        .map(|(l, u, n, _)| {
            let own = |w: &Lin| {
                if needs_upload(w) && w.fold.is_none() {
                    be.upload(&w.as_ref(), *n, n_in)
                } else {
                    None
                }
            };
            [own(l), u.and_then(own)]
        })
        .collect();
    fn dev<'d>(w: &'d Lin, own: &'d Option<crate::gpu::DeviceWeight>, n: usize, n_in: usize) -> Option<&'d crate::gpu::DeviceWeight> {
        match own {
            Some(d) => Some(d),
            None if needs_upload(w) => None,
            None => w.device_weight(n, n_in),
        }
    }
    let mut rj: Vec<crate::gpu::RowsJob> = Vec::with_capacity(jobs.len());
    for ((l, u, n, y), own) in jobs.iter_mut().zip(&owned) {
        let Some(d) = dev(l, &own[0], *n, n_in) else { return false };
        let up = match u {
            Some(u) => match dev(u, &own[1], *n, n_in) {
                Some(du) => Some((u.as_ref(), du)),
                None => return false,
            },
            None => None,
        };
        rj.push(crate::gpu::RowsJob {
            w: l.as_ref(),
            dev: d,
            up,
            n_out: *n,
            y,
        });
    }
    let _timer = prof::start(Cat::Matmul);
    be.matvec_rows(x, t, n_in, &mut rj)
}

/// The CPU part of [`linear_multi`]: one fused region per storage format (GGUF checkpoints mix
/// formats freely, so mixed batches are split; GGUF matrices of different types share one).
fn linear_multi_cpu(jobs: &mut [(&Lin, usize, &mut [f32])], n_in: usize, x: &[f32], t: usize) {
    let fmt = |l: &Lin| match &l.w {
        Weight::Bf16(..) => 0,
        Weight::Q8(_) => 1,
        Weight::Q4(_) => 2,
        // LookAtMyQuant codes of a few tokens: their own decode kernel (`crate::lamq::run_jobs`).
        Weight::Gguf(m) if m.kind.is_lamq() && t <= crate::lamq::DECODE_MAX_T => 4,
        Weight::Gguf(_) => 3,
    };
    let f0 = fmt(jobs[0].0);
    if f0 == 4 && jobs.iter().all(|(l, _, _)| fmt(l) == 4) {
        let mut v: Vec<(&GgufMatrix, &mut [f32])> = jobs
            .iter_mut()
            .map(|(l, _, y)| match &l.w {
                Weight::Gguf(m) => (m, &mut **y),
                _ => unreachable!(),
            })
            .collect();
        crate::lamq::matmul_multi(&mut v, x, t);
        return;
    }
    if jobs.iter().any(|(l, _, _)| fmt(l) != f0) {
        for f in 0..5 {
            let mut sub: Vec<(&Lin, usize, &mut [f32])> = jobs
                .iter_mut()
                .filter(|(l, _, _)| fmt(l) == f)
                .map(|(l, n, y)| (*l, *n, &mut **y))
                .collect();
            if !sub.is_empty() {
                linear_multi_cpu(&mut sub, n_in, x, t);
            }
        }
        return;
    }
    fn mats<'m, M>(jobs: &'m mut [(&Lin, usize, &mut [f32])], get: impl Fn(&'m Weight) -> &'m M) -> Vec<(&'m M, &'m mut [f32])> {
        jobs.iter_mut().map(|(l, _, y)| (get(&l.w), &mut **y)).collect()
    }
    match f0 {
        0 => {
            let mut v: Vec<(&[u16], usize, &mut [f32])> = jobs
                .iter_mut()
                .map(|(l, n, y)| match &l.w {
                    Weight::Bf16(w, _) => (&w[..], *n, &mut **y),
                    _ => unreachable!(),
                })
                .collect();
            matmul_multi(&mut v, n_in, x, t);
        }
        1 => matmul_quant_multi(
            &mut mats(jobs, |w| match w {
                Weight::Q8(m) => m,
                _ => unreachable!(),
            }),
            x,
            t,
        ),
        2 => matmul_quant_multi(
            &mut mats(jobs, |w| match w {
                Weight::Q4(m) => m,
                _ => unreachable!(),
            }),
            x,
            t,
        ),
        _ => matmul_quant_multi(
            &mut mats(jobs, |w| match w {
                Weight::Gguf(m) => m,
                _ => unreachable!(),
            }),
            x,
            t,
        ),
    }
}

/// Grouped matmuls on the CPU (see [`matmul_grouped`]): `ls[j]` over rows `segs[j]` of `x`.
/// All weights must have the same shape and precision.
pub(crate) fn linear_grouped(ls: &[&Lin], segs: &[(usize, usize)], n_out: usize, n_in: usize, x: &[f32], y: &mut [f32]) {
    linear_grouped_projections([ls], segs, n_out, n_in, &GroupedInput::Contiguous(x), [y]);
}

/// Fused or separate expert projections over the same routed rows.
/// Different weight types keep their own kernels.
pub(crate) fn linear_grouped_projections<const N: usize>(
    ls: [&[&Lin]; N],
    segs: &[(usize, usize)],
    n_out: usize,
    n_in: usize,
    x: &GroupedInput,
    ys: [&mut [f32]; N],
) {
    assert!(
        ls.iter().flat_map(|a| a.iter()).all(|l| l.fold.is_none()),
        "Hadamard-folded weights in a grouped matmul"
    );
    let first = &ls[0][0].w;
    if N > 1
        && ls
            .iter()
            .any(|bank| std::mem::discriminant(&bank[0].w) != std::mem::discriminant(first))
    {
        for (bank, y) in ls.into_iter().zip(ys) {
            linear_grouped_projections([bank], segs, n_out, n_in, x, [y]);
        }
        return;
    }
    macro_rules! quant {
        ($kind:ident) => {{
            let banks = ls.map(|layers| {
                layers
                    .iter()
                    .map(|l| match &l.w {
                        Weight::$kind(m) => m,
                        _ => panic!("mixed precision in grouped matmul"),
                    })
                    .collect::<Vec<_>>()
            });
            grouped_projections(banks.each_ref().map(Vec::as_slice), segs, x, ys);
        }};
    }
    match first {
        Weight::Bf16(..) => {
            for (bank, y) in ls.into_iter().zip(ys) {
                let ws: Vec<&[u16]> = bank
                    .iter()
                    .map(|l| match &l.w {
                        Weight::Bf16(w, _) => &w[..],
                        _ => panic!("mixed precision in grouped matmul"),
                    })
                    .collect();
                matmul_grouped(&ws, segs, n_out, n_in, x.gathered(), y);
            }
        }
        Weight::Q8(_) => quant!(Q8),
        Weight::Q4(_) => quant!(Q4),
        Weight::Gguf(_) => quant!(Gguf),
    }
}

/// Whether [`linear_multi`] runs an `n_out x n_in` matmul of `t` rows of `l` on the CPU decode
/// kernels (so [`linear_batch_q`] can take it): not with an accelerator that wants the op, float
/// storage, or more than [`decode_max_tokens`] rows (the f32 GEMM). This is about the base
/// matmul: the caller adds the update of an active LoRA itself ([`Lin::active_lora`]), from the
/// float inputs, after [`linear_batch_q`].
pub(crate) fn cpu_decode_kernels(l: &Lin, n_out: usize, n_in: usize, t: usize) -> bool {
    if l.fold.is_some()
        || t > decode_max_tokens()
        || crate::gpu::active().is_some_and(|b| {
            let rows = crate::gpu::asked_rows(t);
            if l.is_transient() {
                b.wants_transient(n_out, n_in, rows)
            } else {
                b.wants(n_out, n_in, rows)
            }
        })
    {
        return false;
    }
    match &l.w {
        Weight::Q8(_) | Weight::Q4(_) => true,
        Weight::Gguf(m) => !m.kind.is_float(),
        Weight::Bf16(..) => false,
    }
}

/// Matmuls with their own quantized inputs on the CPU, one parallel region per storage format
/// (see [`matmul_quant_batch`]): job `(l, i, y)` is `y = xs[i] l^T`. Every job must pass
/// [`cpu_decode_kernels`] (checked by the caller).
pub(crate) fn linear_batch_q(xs: &[crate::quant::QAct], jobs: &mut [(&Lin, usize, &mut [f32])]) {
    let mut q8: Vec<(&QMatrix, usize, &mut [f32])> = Vec::new();
    let mut q4: Vec<(&Q4Matrix, usize, &mut [f32])> = Vec::new();
    let mut gg: Vec<(&GgufMatrix, usize, &mut [f32])> = Vec::new();
    for (l, i, y) in jobs.iter_mut() {
        match &l.w {
            Weight::Q8(m) => q8.push((m, *i, &mut **y)),
            Weight::Q4(m) => q4.push((m, *i, &mut **y)),
            Weight::Gguf(m) => gg.push((m, *i, &mut **y)),
            Weight::Bf16(..) => panic!("bf16 weights in a batched quantized matmul"),
        }
    }
    matmul_quant_batch(xs, &mut q8);
    matmul_quant_batch(xs, &mut q4);
    matmul_quant_batch(xs, &mut gg);
}

/// `act(gate x, up x)` for `t` rows of `x` quantized as the next matmul's input, in one parallel
/// region ([`crate::kernels::matmul_quant_glu`]), when both run on the CPU decode kernels
/// ([`cpu_decode_kernels`]) in the same storage without a LoRA update (None otherwise: the
/// caller runs the steps one by one). With the result, [`linear_batch_q`] gives the down
/// projection bit-identical to `linear` of the activations.
pub(crate) fn linear_glu_q(
    gate: &Lin,
    up: &Lin,
    inter: usize,
    n_in: usize,
    x: &[f32],
    t: usize,
    act: crate::moe::Act,
) -> Option<crate::quant::QAct> {
    if !crate::kernels::glu_fused()
        || !inter.is_multiple_of(crate::quant::QBLOCK)
        || [gate, up]
            .iter()
            .any(|l| l.active_lora().is_some() || !cpu_decode_kernels(l, inter, n_in, t))
    {
        return None;
    }
    let f = |g: &mut [f32], u: &mut [f32]| act.apply_serial(g, u);
    match (&gate.w, &up.w) {
        (Weight::Q8(g), Weight::Q8(u)) => Some(crate::kernels::matmul_quant_glu(g, u, x, t, &f)),
        (Weight::Q4(g), Weight::Q4(u)) => Some(crate::kernels::matmul_quant_glu(g, u, x, t, &f)),
        (Weight::Gguf(g), Weight::Gguf(u)) => Some(crate::kernels::matmul_quant_glu(g, u, x, t, &f)),
        _ => None,
    }
}

/// Several gated projections and plain matmuls in one parallel region on the CPU decode kernels
/// ([`crate::kernels::matmul_quant_glu_batch`]): `glu` lists `(gate, g0, up, u0, x, down)`, rows
/// `g0..g0 + inter` of `gate` and `u0..u0 + inter` of `up` against `xs[x]`. `plain` jobs are as
/// [`linear_batch_q`]'s. Returns one input per gated job quantized for its `down` matrix,
/// or None, with nothing done, unless every gate, up and plain matrix has the same storage
/// and passes [`cpu_decode_kernels`] and none has an active LoRA.
#[allow(clippy::type_complexity)]
pub(crate) fn linear_glu_batch_q(
    xs: &[crate::quant::QAct],
    glu: &[(&Lin, usize, &Lin, usize, usize, &Lin)],
    inter: usize,
    act: crate::moe::Act,
    plain: &mut [(&Lin, usize, &mut [f32])],
    side: Option<(usize, &(dyn Fn(usize) + Sync))>,
) -> Option<Vec<crate::quant::QAct>> {
    use crate::kernels::GluJob;
    if !crate::kernels::glu_fused() || !inter.is_multiple_of(crate::quant::QBLOCK) {
        return None;
    }
    // (n_out, n_in) of quantized storage.
    fn dims(l: &Lin) -> Option<(usize, usize)> {
        use crate::kernels::QMat;
        match &l.w {
            Weight::Q8(m) => Some((m.n_out(), m.n_in())),
            Weight::Q4(m) => Some((m.n_out(), m.n_in())),
            Weight::Gguf(m) => Some((m.n_out(), m.n_in())),
            Weight::Bf16(..) => None,
        }
    }
    let ok = |l: &Lin, t: usize| l.active_lora().is_none() && dims(l).is_some_and(|(n_out, n_in)| cpu_decode_kernels(l, n_out, n_in, t));
    let fmt = |l: &Lin| match &l.w {
        Weight::Q8(_) => 1,
        Weight::Q4(_) => 2,
        Weight::Gguf(_) => 3,
        Weight::Bf16(..) => 0,
    };
    let f0 = glu.first().map_or(0, |j| fmt(j.0));
    if f0 == 0
        || glu
            .iter()
            .any(|&(g, _, u, _, x, _)| fmt(g) != f0 || fmt(u) != f0 || !ok(g, xs[x].t) || !ok(u, xs[x].t))
        || plain.iter().any(|(l, i, _)| fmt(l) != f0 || !ok(l, xs[*i].t))
    {
        return None;
    }
    let f = |g: &mut [f32], u: &mut [f32]| act.apply_serial(g, u);
    macro_rules! run {
        ($v:ident) => {{
            let jobs: Vec<GluJob<_>> = glu
                .iter()
                .map(|&(g, g0, u, u0, x, down)| match (&g.w, &u.w) {
                    (Weight::$v(gm), Weight::$v(um)) => GluJob {
                        gate: gm,
                        g0,
                        up: um,
                        u0,
                        x,
                        down_q8k: down.decode_q8k(),
                    },
                    _ => unreachable!(),
                })
                .collect();
            let mut pj: Vec<(_, usize, &mut [f32])> = plain
                .iter_mut()
                .map(|(l, i, y)| match &l.w {
                    Weight::$v(m) => (m, *i, &mut **y),
                    _ => unreachable!(),
                })
                .collect();
            crate::kernels::matmul_quant_glu_batch(xs, &jobs, inter, &f, &mut pj, side)
        }};
    }
    Some(match f0 {
        1 => run!(Q8),
        2 => run!(Q4),
        _ => run!(Gguf),
    })
}

pub(crate) fn linear(l: &Lin, n_out: usize, n_in: usize, x: &[f32], t: usize, y: &mut [f32]) {
    linear_multi(&mut [(l, n_out, y)], n_in, x, t);
}

struct PleLayer<'a> {
    gate: Lin<'a>,  // [P, H]
    proj: Lin<'a>,  // [H, P]
    norm: Vec<f32>, // [H]
}

struct PleGlobal<'a> {
    embed: Table<'a>, // [V, L*P]
    proj: Lin<'a>,    // [L*P, H]
    norm: Vec<f32>,   // [P]
}

/// The MoE block of a Gemma 4 26B-A4B layer, run beside the dense MLP on the same residual:
/// the router reads the residual RMS-normed without weight, times `scale / sqrt(hidden)` (folded
/// into `router`), takes the softmax top k renormalized, times `per_expert_scale`; the experts
/// read the residual normed by `ln_pre`, and their sum, normed by `ln_post`, is added to the
/// dense MLP output normed by `ln_post_dense` (then both go through `post_feedforward_layernorm`).
pub(crate) struct GemmaMoe<'a> {
    pub(crate) router: Vec<f32>, // [n_exp, H]
    pub(crate) per_expert_scale: Vec<f32>,
    pub(crate) ln_post_dense: Vec<f32>,
    pub(crate) ln_pre: Vec<f32>,
    pub(crate) ln_post: Vec<f32>,
    pub(crate) experts: crate::moe::Experts<'a>,
}

impl GemmaMoe<'_> {
    /// The routes (expert, weight) of each of the `t` rows of the residual `x`.
    fn route(&self, x: &[f32], t: usize, h: usize, eps: f32) -> Vec<Vec<(usize, f32)>> {
        let ne = self.experts.n_experts();
        let mut logits = vec![0f32; t * ne];
        if let Some(xn) = self.router_input(x, t, h, eps) {
            crate::moe::router_logits(&self.router, &xn, h, t, &mut logits);
        } else {
            for_chunks(&mut logits, ne, t > 1, |ti, l| {
                let mut xn = x[ti * h..(ti + 1) * h].to_vec();
                rmsnorm_inplace(&mut xn, None, eps);
                for (v, w) in l.iter_mut().zip(self.router.chunks(h)) {
                    *v = dot(w, &xn);
                }
            });
        }
        self.routes(&logits)
    }

    /// The router's input rows (the residual RMS-normed) when its logits are computed in chunks
    /// of experts ([`crate::moe::router_chunked`]).
    fn router_input(&self, x: &[f32], t: usize, h: usize, eps: f32) -> Option<Vec<f32>> {
        if !crate::moe::router_chunked(t, self.experts.n_experts()) {
            return None;
        }
        let mut xn = x[..t * h].to_vec();
        for r in xn.chunks_mut(h) {
            rmsnorm_inplace(r, None, eps);
        }
        Some(xn)
    }

    /// The routes (expert, weight) of each row of router logits.
    fn routes(&self, logits: &[f32]) -> Vec<Vec<(usize, f32)>> {
        let k = self.experts.top_k;
        logits
            .chunks(self.experts.n_experts())
            .map(|l| {
                let mut r = crate::moe::route_top_k(l, k);
                for (e, w) in r.iter_mut() {
                    *w *= self.per_expert_scale[*e];
                }
                r
            })
            .collect()
    }
}

pub struct Layer<'a> {
    pub sliding: bool,
    pub hd: usize,
    pub n_kv: usize,
    pub kv_src: usize,
    pub own_kv: bool,
    pub k_eq_v: bool,
    pub inter: usize,
    q: Lin<'a>,
    k: Option<Lin<'a>>,
    v: Option<Lin<'a>>,
    o: Lin<'a>,
    // Norm weights in f32 (with Gemma 3's `1 +` folded in).
    q_norm: Vec<f32>,
    k_norm: Option<Vec<f32>>,
    ln_in: Vec<f32>,
    ln_post_attn: Vec<f32>,
    ln_pre_ffn: Vec<f32>,
    ln_post_ffn: Vec<f32>,
    gate: Lin<'a>,
    up: Lin<'a>,
    down: Lin<'a>,
    /// Muse Glimmer: the gate of the attended values, `[heads * head_dim, hidden]`.
    attn_gate: Option<Lin<'a>>,
    /// Muse Glimmer's NVFP4 release: the scales of the MLP's quantized activations (ModelOpt's
    /// `input_scale`), of the input of the gate and up projections and of the down
    /// projection's ([`crate::glimmer::nvfp4_act`]).
    pub act_scale: Option<(f32, f32)>,
    ple: Option<PleLayer<'a>>,
    moe: Option<GemmaMoe<'a>>,
    layer_scalar: f32,
}

impl<'a> Model<'a> {
    /// The int8 layers with row scales (ComfyUI's int8 ConvRot text encoders) replaced by Q8
    /// views of their bytes (`Lin::q8_view_of_i8`), which the device's GEMMs and plans take
    /// (their Hadamard transform as the plan's `Op::Fold`); returns the replaced layers, which
    /// must outlive the model's use of the views (they hold the bytes when not mapped).
    pub fn q8_views_of_i8(&mut self) -> Vec<Lin<'a>> {
        let mut old = Vec::new();
        let mut swap = |l: &mut Lin<'a>| {
            if let Some(v) = l.q8_view_of_i8() {
                old.push(std::mem::replace(l, v));
            }
        };
        for layer in &mut self.layers {
            swap(&mut layer.q);
            swap(&mut layer.o);
            swap(&mut layer.gate);
            swap(&mut layer.up);
            swap(&mut layer.down);
            if let Some(k) = &mut layer.k {
                swap(k);
            }
            if let Some(v) = &mut layer.v {
                swap(v);
            }
            if let Some(g) = &mut layer.attn_gate {
                swap(g);
            }
        }
        old
    }
}

pub struct Model<'a> {
    pub cfg: TextConfig,
    pub quant: Quant,
    embed: Table<'a>, // [V, H] for lookups
    head: Lin<'a>,    // tied LM head (same values as `embed`)
    ple: Option<PleGlobal<'a>>,
    pub layers: Vec<Layer<'a>>,
    final_norm: Vec<f32>,
    inv_freq_sliding: Vec<f32>,
    inv_freq_full: Vec<f32>,
    /// Weight streaming: unit 0 is the PLE projection when there is one, then the layers, then
    /// the LM head (see [`Model::stream_units`]).
    stream: Option<crate::stream::StreamHook>,
    /// How new sessions' attention caches store keys and values ([`Model::set_kv_cache`];
    /// None: [`crate::gpu::session_kv_fmt`] decides, as each session is made).
    kv_half: Option<KvFmt>,
    /// Single-token decoding on the GPU (see `model_gpu.rs`), compiled on first use.
    gpu_plans: crate::gpu::decode::PlanCache,
    /// A model too large for the card: its first layers on the host, the rest on the device
    /// (`gpu_hybrid::Hybrid`), decided at the first plan asked for and looked at again while it
    /// runs.
    hybrid: crate::gpu::decode::HybridCell<gpu_hybrid::Hybrid>,
    /// Streamed with on-demand experts: GPU or CPU decoding, measured (see `DeviceChoice`).
    stream_choice: crate::gpu::decode::DeviceChoice,
    /// The int8 planes the CPU's decode kernels round this model's activations to
    /// ([`crate::quant::ActPlanes`]) and those of the output head's input; `None` leaves the
    /// process's (`OXINFER_ACT_PLANES`, one plane by default). [`default_act_planes`] at load:
    /// three for a model with routed experts (Gemma 4 26B-A4B).
    pub act_planes: Option<(crate::quant::ActPlanes, usize)>,
    /// The CPU's prompt GEMM where none is selected (`OXINFER_PREFILL_GEMM`,
    /// [`crate::kernels::set_prefill_gemm`]); `None`: the engine's default
    /// ([`crate::kernels::PrefillGemm::Fast`]). [`default_prompt_gemm`] at load.
    pub prompt_gemm: Option<crate::kernels::PrefillGemm>,
}

/// What a prompt pass of a model whose MLPs read quantized inputs (Muse Glimmer's NVFP4
/// release) sends to a Metal device (`OXINFER_METAL_NVFP4_PRODUCTS`).
///
/// On the released weights the choice is one of speed: each of the 104 quantizers turns a
/// difference in a product's last bit into another code now and then, so any two orders of
/// adding the products part as far as these do. A 219-token text on an M3 Ultra, every
/// position's logits against the CPU's one pass: mean KL 4.3e-2 for the CPU itself in passes
/// of 16, 4.4e-2 for the half-precision plan (288 tok/s) and 4.4e-2 for the float32 products
/// (113 tok/s). A tiny random model is another matter (1.9 of 3.9 in logits with the
/// half-precision operands, 6e-6 with float32): its tests ask for `float32`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum QuantizedProducts {
    /// Its passes as the other models': prefill plans and products with half-precision
    /// operands (the default).
    Half,
    /// Its matrix products computed in float32 (`float32`): no prefill plan, a host pass
    /// with the device's float32 products.
    Float32,
    /// Nothing (`cpu` or `0`).
    Cpu,
}

/// See [`QuantizedProducts`].
pub(crate) fn metal_quantized_products() -> QuantizedProducts {
    match std::env::var("OXINFER_METAL_NVFP4_PRODUCTS").as_deref().map(str::trim) {
        Ok("float32" | "exact") => QuantizedProducts::Float32,
        Ok("cpu" | "0") => QuantizedProducts::Cpu,
        _ => QuantizedProducts::Half,
    }
}

/// The int8 planes of a model's CPU decode activations at load ([`Model::act_planes`]):
/// `OXINFER_GEMMA_ACT_PLANES` for every model of this loader (one digit for all products, or
/// five: attention and dense projections, the experts' gate / up, their down, a dense MLP's
/// down, the output head), else [`MOE_DECODE_PLANES`] (the head [`HEAD_PLANES`] at most) for
/// a model with routed experts and [`DENSE_DECODE_PLANES`] for one without.
pub fn default_act_planes(cfg: &TextConfig) -> Option<(crate::quant::ActPlanes, usize)> {
    let n = if cfg.moe().is_some() {
        MOE_DECODE_PLANES
    } else {
        DENSE_DECODE_PLANES
    };
    env_act_planes().or(Some((crate::quant::ActPlanes::all(n), n.min(HEAD_PLANES))))
}

/// `OXINFER_GEMMA_ACT_PLANES` ([`default_act_planes`]).
fn env_act_planes() -> Option<(crate::quant::ActPlanes, usize)> {
    static E: std::sync::OnceLock<Option<(crate::quant::ActPlanes, usize)>> = std::sync::OnceLock::new();
    *E.get_or_init(|| {
        let v = std::env::var("OXINFER_GEMMA_ACT_PLANES").ok();
        let (p, more) = v.as_deref().and_then(crate::quant::ActPlanes::parse)?;
        Some((p, more.first().copied().unwrap_or(p.dense)))
    })
}

/// The int8 planes a device's decode plans of a model take ([`crate::gpu_decode::Graph::act_planes`];
/// 0: the backend's own): the model's own where it has routed experts or where
/// `OXINFER_GEMMA_ACT_PLANES` set them, as before; a dense model's [`DENSE_DECODE_PLANES`]
/// are the CPU kernels' alone (a device's plans were measured with one plane, and with more
/// they leave their prefill plans: `cuda_decode.rs`).
pub(crate) fn device_act_planes(cfg: &TextConfig, planes: Option<(crate::quant::ActPlanes, usize)>) -> usize {
    if cfg.moe().is_none() && env_act_planes().is_none() {
        return 0;
    }
    planes.map_or(0, |(p, _)| p.dense.max(p.expert_in).max(p.expert_down).max(p.mlp_down))
}

/// The CPU prompt GEMM of a model where none is selected ([`Model::prompt_gemm`]):
/// [`crate::kernels::routed_prompt_gemm`] for a model with routed experts, else none (the
/// engine's default). `OXINFER_PREFILL_GEMM=fast` (or `f32`, `int8x2`) selects another.
pub fn default_prompt_gemm(cfg: &TextConfig) -> Option<crate::kernels::PrefillGemm> {
    cfg.moe().is_some().then(crate::kernels::routed_prompt_gemm)
}

/// The planes of [`default_act_planes`] for a model with routed experts, without the
/// environment's. Gemma 4 26B-A4B's routers turn the rounding of one plane into other experts,
/// more than Inkling-2's and Qwen4's do: on a DGX Spark (Q4_0, seven prompts, 200 greedy
/// tokens each after a float prompt pass) a step is 4.0e-3 to 1.2e-1 in mean KL from the float
/// pass with one plane and five of the seven texts part from the float pass's; with two,
/// 3.2e-6 to 2.2e-2 and one parts; with three, 2.7e-11 to 6.1e-5 and none does, at 36.0 to
/// 38.1, 34.7 to 35.9 and 31.9 to 34.1 tok/s (docs/gemma-4-26b.md). A prompt on the engine's
/// default GEMM (one plane) is 0.5 to 2.6 from the float pass at its positions, and six of
/// the seven texts decoded after it part: [`default_prompt_gemm`].
pub const MOE_DECODE_PLANES: usize = 3;

/// The planes of [`default_act_planes`] for a model without routed experts, without the
/// environment's: two. One plane (7 bits a value) was the default until December 2026, as
/// it is for the other dense families, and on quantized weights (`--quant q8` / `q4`, a
/// GGUF file) it is not a small rounding on this one: CellGemma E4B as `q8` on a DGX
/// Spark's CPU, 100 greedy steps after a float prompt pass, is 4.7e-3 to 4.9e-3 nats a
/// step in mean from the float pass (3.9e-2 at most) and its text parts from the float
/// pass's at step 24 and 43 of two prompts; one step after `<bos>` and one more token it
/// is half a nat from its own exact products, which took a sound CUDA device out of use
/// at every load until the device check learned of it (docs/platforms.md, "The CPU's own
/// rounding"). With two planes: 7e-8 to 9e-8 (7e-7 at most), no text parts, for 1 to 2% of
/// the decode speed there (docs/cellgemma.md has the x86-64 figures). A third buys
/// nothing that shows (2e-9). Bf16 weights have no int8 kernels and are as they were.
pub const DENSE_DECODE_PLANES: usize = 2;

/// Most planes of the output head's input by default (it feeds nothing back).
pub const HEAD_PLANES: usize = 2;

/// Asks for the spare capacity of `b` on transparent huge pages (Linux; a hint, ignored where
/// the system has none or for small buffers), as [`crate::huge_alloc::advise`] gives it: taken
/// back, and none given for a while, when the first huge page's write waits for memory to be
/// compacted. (A plain `madvise` hinted every reserved cache: on a machine with few free
/// blocks of 2 MB, a 512-token prompt's keys and values of Gemma 4 31B's 39 device layers,
/// 596 MB, took 1.2 to 2.3 s to land in the host caches, 2,608 compaction stalls in a run.)
fn advise_huge<T>(b: &mut Vec<T>) {
    let sz = std::mem::size_of::<T>();
    let spare = (b.capacity() - b.len()) * sz;
    // SAFETY: the spare capacity is this Vec's own memory, which nothing reads or writes yet.
    let start = unsafe { b.as_mut_ptr().add(b.len()) } as *mut u8;
    crate::huge_alloc::advise(start, spare);
}

/// The size of a KV cache's buffer from which [`LayerCache`]'s growth copies it over the
/// thread pool ([`par_copy_into`]) rather than through the allocator's `realloc`. A prompt
/// that took Gemma 3 4B's caches (34 layers) past their room at 6,144 positions waited 140 ms
/// for `realloc` to copy them on one thread (2048 tokens on an RTX 5080: 346 ms in all).
const PAR_MOVE_BYTES: usize = 8 << 20;

/// `src`'s elements appended to the empty `dst` (which has room for them), the copy spread
/// over the thread pool.
fn par_copy_into<T: Copy + Send + Sync>(dst: &mut Vec<T>, src: &[T]) {
    const CHUNK_BYTES: usize = 1 << 18;
    let chunk = (CHUNK_BYTES / std::mem::size_of::<T>().max(1)).max(1);
    assert!(dst.is_empty() && dst.capacity() >= src.len());
    let d = dst.as_mut_ptr() as usize;
    let s = src.as_ptr() as usize;
    let n = src.len();
    crate::pool::run(n.div_ceil(chunk), &|i| {
        let a = i * chunk;
        let len = chunk.min(n - a);
        // SAFETY: chunk `i` of `dst`'s capacity, written by this job only, from `src`'s.
        unsafe { std::ptr::copy_nonoverlapping((s as *const T).add(a), (d as *mut T).add(a), len) };
    });
    // SAFETY: every element up to `n` was written above.
    unsafe { dst.set_len(n) };
}

/// `dst.extend_from_slice(src)` with the copy spread over the thread pool.
fn par_extend(dst: &mut Vec<f32>, src: &[f32]) {
    const CHUNK: usize = 1 << 16;
    dst.reserve(src.len());
    let old = dst.len();
    let d = dst.spare_capacity_mut().as_mut_ptr() as usize;
    let s = src.as_ptr() as usize;
    let n = src.len();
    crate::pool::run(n.div_ceil(CHUNK), &|i| {
        let a = i * CHUNK;
        let len = CHUNK.min(n - a);
        // SAFETY: chunk `i` of the reserved spare capacity, written by this job only.
        unsafe { std::ptr::copy_nonoverlapping((s as *const f32).add(a), (d as *mut f32).add(a), len) };
    });
    // SAFETY: every element of the extension was written above.
    unsafe { dst.set_len(old + n) };
}

/// [`par_extend`] from half values (a device's half cache rows, a snapshot's).
fn par_extend_f16(dst: &mut Vec<f32>, src: &[half::f16]) {
    const CHUNK: usize = 1 << 15;
    dst.reserve(src.len());
    let old = dst.len();
    let d = dst.spare_capacity_mut().as_mut_ptr() as usize;
    let n = src.len();
    let job = |i: usize| {
        let a = i * CHUNK;
        let len = CHUNK.min(n - a);
        // SAFETY: chunk `i` of the reserved spare capacity, written by this job only.
        let out = unsafe { std::slice::from_raw_parts_mut((d as *mut f32).add(a), len) };
        half::slice::HalfFloatSliceExt::convert_to_f32_slice(&src[a..a + len], out);
    };
    if n <= CHUNK {
        if n > 0 {
            job(0);
        }
    } else {
        crate::pool::run(n.div_ceil(CHUNK), &job);
    }
    // SAFETY: every element of the extension was written above.
    unsafe { dst.set_len(old + n) };
}

/// `src` rounded to half into `dst` (as long) as the devices round a cache's keys and values
/// (CUDA's `kv_f2h`, Metal's `kv_store`): to nearest even, clamped to half's finite range (a NaN
/// to its lower end, as `fmaxf` / `fminf`). The host's half caches hold the device's bits.
pub(crate) fn round_half(dst: &mut [half::f16], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    let mut tmp = [0f32; 256];
    for (o, s) in dst.chunks_mut(256).zip(src.chunks(256)) {
        let t = &mut tmp[..s.len()];
        for (t, &x) in t.iter_mut().zip(s) {
            // (Not `clamp`, which keeps a NaN.)
            #[allow(clippy::manual_clamp)]
            {
                *t = x.max(-65504.0).min(65504.0);
            }
        }
        half::slice::HalfFloatSliceExt::convert_from_f32_slice(o, t);
    }
}

/// Rows of f32 `src` appended to `dst` rounded to half ([`round_half`]), converted by all
/// threads when there are many.
fn extend_half(dst: &mut Vec<half::f16>, src: &[f32]) {
    const CHUNK: usize = 1 << 15;
    dst.reserve(src.len());
    let old = dst.len();
    let n = src.len();
    let d = dst.spare_capacity_mut().as_mut_ptr() as usize;
    let job = |i: usize| {
        let a = i * CHUNK;
        let len = CHUNK.min(n - a);
        // SAFETY: chunk `i` of the reserved spare capacity, written by this job only.
        let out = unsafe { std::slice::from_raw_parts_mut((d as *mut half::f16).add(a), len) };
        round_half(out, &src[a..a + len]);
    };
    if n <= CHUNK {
        if n > 0 {
            job(0);
        }
    } else {
        crate::pool::run(n.div_ceil(CHUNK), &job);
    }
    // SAFETY: every element of the extension was written above.
    unsafe { dst.set_len(old + n) };
}

/// The keys and values of a [`LayerCache`] as stored (`T`: f32, or half for a half cache),
/// `[len, n_kv, hd]` each.
#[derive(Clone, Copy)]
pub(crate) struct KvView<'a, T> {
    k: &'a [T],
    v: &'a [T],
    n_kv: usize,
    hd: usize,
}

impl<'a, T> KvView<'a, T> {
    #[inline(always)]
    pub(crate) fn k_at(&self, pos: usize, kvh: usize) -> &'a [T] {
        let o = (pos * self.n_kv + kvh) * self.hd;
        &self.k[o..o + self.hd]
    }
    #[inline(always)]
    pub(crate) fn v_at(&self, pos: usize, kvh: usize) -> &'a [T] {
        let o = (pos * self.n_kv + kvh) * self.hd;
        &self.v[o..o + self.hd]
    }
    /// The keys of KV head `kvh` from position `pos` on: one every `n_kv * hd` values.
    #[inline(always)]
    pub(crate) fn k_from(&self, pos: usize, kvh: usize) -> &'a [T] {
        &self.k[(pos * self.n_kv + kvh) * self.hd..]
    }
    /// The values of KV head `kvh` from position `pos` on: one every `n_kv * hd` values.
    #[inline(always)]
    pub(crate) fn v_from(&self, pos: usize, kvh: usize) -> &'a [T] {
        &self.v[(pos * self.n_kv + kvh) * self.hd..]
    }
}

/// Positions a KV cache that holds room for `room` takes when it must hold `need`: an eighth
/// more than `need` (the decode steps after a prompt append without moving it) and a quarter
/// more than `room` at least (a cache that decoding fills grows by a constant factor: a
/// logarithmic number of moves), in multiples of 256. In place of the next power of two, which
/// held up to twice the positions in use: a 33,000-token prompt took room for 65,536, and the
/// CUDA copies of the caches, zeroed device memory, as much (docs/performance.md). Never more
/// than `limit` (the model's context length, [`LayerCache::set_limit`]) unless `need` is (then
/// as without one, no move per position past it): the
/// eighth reserved up to 12% past the positions a session can reach (a 131,072-position
/// prompt took room for 147,712).
pub(crate) fn kv_grow(room: usize, need: usize, limit: usize) -> usize {
    if need < room {
        return room;
    }
    (need + 1 + need / 8)
        .max(room + room / 4)
        .next_multiple_of(256)
        .min(if need <= limit { limit } else { usize::MAX })
}

/// How a [`LayerCache`] stores its keys and values (`kv_cache`): f32, IEEE half, or q8 head rows
/// (`crate::kv_q8`).
pub(crate) use crate::inkling::KvCache as KvFmt;

/// The format a cache of head rows of `hd` takes when `fmt` is asked for: q8 needs whole blocks
/// of 32 values (others then hold half rows).
pub(crate) fn kv_fmt_for(fmt: KvFmt, hd: usize) -> KvFmt {
    if fmt == KvFmt::Q8 && !crate::kv_q8::fits(hd) {
        KvFmt::F16
    } else {
        fmt
    }
}

/// Bytes of a position's keys (or values) of `n_kv` heads of `hd` in format `fmt`.
pub(crate) fn kv_row_bytes(fmt: KvFmt, n_kv: usize, hd: usize) -> usize {
    match kv_fmt_for(fmt, hd) {
        KvFmt::F32 => n_kv * hd * 4,
        KvFmt::F16 => n_kv * hd * 2,
        _ => n_kv * crate::kv_q8::row_bytes(hd),
    }
}

#[derive(Clone)]
pub struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
    /// A half cache's keys and values (`kv_cache=f16`), in place of `k` and `v`, which then stay
    /// empty: written rounded to nearest, read by the attention kernels widened exactly.
    kh: Vec<half::f16>,
    vh: Vec<half::f16>,
    /// A q8 cache's head rows (`kv_cache=q8`, `crate::kv_q8`), in place of the others.
    kq: Vec<u8>,
    vq: Vec<u8>,
    fmt: KvFmt,
    pub n_kv: usize,
    pub hd: usize,
    pub len: usize,
    /// An extra row of `aux_dim` per cached position (Mistral 5 and MiniMax M3
    /// indexer keys), dropped with the positions. Empty for other models.
    aux: Vec<f32>,
    pub aux_dim: usize,
    /// Positions unchanged since a device copy of the cache last synced (truncations lower it;
    /// see `crate::gpu::decode`).
    pub(crate) kept: usize,
    /// As `kept`, for the keys alone ([`Self::set_v`] does not lower it; raised only by the CUDA
    /// plans, which take the larger of the two): a copy then sends only the values of the
    /// positions in between (Qwen4-Exp's pooled indexer keys, rewritten on the host after every
    /// prefill step).
    pub(crate) kept_k: usize,
    /// Positions a session of the model can hold (its context length; `usize::MAX`: unknown):
    /// the room [`kv_grow`] takes stops there.
    limit: usize,
}

/// Initialized rows of a cache being restored, in the precision the session uses.
pub(crate) enum KvRowsMut<'a> {
    F32(&'a mut [f32], &'a mut [f32]),
    F16(&'a mut [half::f16], &'a mut [half::f16]),
    Q8(&'a mut [u8], &'a mut [u8]),
}

impl LayerCache {
    pub(crate) fn new(n_kv: usize, hd: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            kh: Vec::new(),
            vh: Vec::new(),
            kq: Vec::new(),
            vq: Vec::new(),
            fmt: KvFmt::F32,
            n_kv,
            hd,
            len: 0,
            aux: Vec::new(),
            aux_dim: 0,
            kept: 0,
            kept_k: 0,
            limit: usize::MAX,
        }
    }
    /// Takes room for at most `n` positions in all, but for positions pushed past them (the
    /// model's context length, [`kv_grow`]).
    pub(crate) fn set_limit(&mut self, n: usize) {
        self.limit = n.max(1);
    }
    /// An empty cache storing half keys and values (see [`Self::is_half`]) when `half`.
    #[allow(dead_code)]
    pub(crate) fn new_with(n_kv: usize, hd: usize, half: bool) -> Self {
        Self::new_fmt(n_kv, hd, if half { KvFmt::F16 } else { KvFmt::F32 })
    }
    /// An empty cache storing its rows as `fmt` ([`kv_fmt_for`]: q8 for head rows of whole
    /// blocks of 32, else half).
    pub(crate) fn new_fmt(n_kv: usize, hd: usize, fmt: KvFmt) -> Self {
        Self {
            fmt: kv_fmt_for(fmt, hd),
            ..Self::new(n_kv, hd)
        }
    }
    /// Whether keys and values are stored as half (`kv_cache=f16`): the f32 accessors
    /// ([`Self::k_at`], [`Self::data`], ...) are then not available, and only the attention of
    /// `attention_ext` / `attention_rows` reads it (`Self::view_half`).
    pub fn is_half(&self) -> bool {
        self.fmt == KvFmt::F16
    }
    /// Whether keys and values are stored as q8 head rows (`kv_cache=q8`, `crate::kv_q8`): as
    /// for a half cache, only the attention of `attention_ext` / `attention_rows` reads it.
    pub fn is_q8(&self) -> bool {
        self.fmt == KvFmt::Q8
    }
    /// Whether keys and values are f32 rows (the f32 accessors are available).
    pub fn is_f32(&self) -> bool {
        self.fmt == KvFmt::F32
    }
    /// How it stores keys and values.
    pub fn fmt(&self) -> KvFmt {
        self.fmt
    }
    /// The f32 rows (of a cache that is not half).
    #[inline]
    pub(crate) fn view(&self) -> KvView<'_, f32> {
        assert!(self.is_f32(), "a {:?} KV cache read as f32", self.fmt);
        KvView {
            k: &self.k,
            v: &self.v,
            n_kv: self.n_kv,
            hd: self.hd,
        }
    }
    /// The half rows (of a half cache).
    #[inline]
    pub(crate) fn view_half(&self) -> KvView<'_, half::f16> {
        assert!(self.is_half(), "a {:?} KV cache read as half", self.fmt);
        KvView {
            k: &self.kh,
            v: &self.vh,
            n_kv: self.n_kv,
            hd: self.hd,
        }
    }
    /// The q8 head rows (of a q8 cache).
    #[inline]
    pub(crate) fn view_q8(&self) -> crate::kv_q8::View<'_> {
        assert!(self.is_q8(), "a {:?} KV cache read as q8", self.fmt);
        crate::kv_q8::View {
            k: &self.kq,
            v: &self.vq,
            n_kv: self.n_kv,
            hd: self.hd,
        }
    }
    /// Bytes of memory it holds (its allocated rows).
    pub fn heap_bytes(&self) -> usize {
        (self.k.capacity() + self.v.capacity() + self.aux.capacity()) * 4
            + (self.kh.capacity() + self.vh.capacity()) * 2
            + self.kq.capacity()
            + self.vq.capacity()
    }
    /// A cache holding `k` and `v` (`[len, n_kv, hd]` each).
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn from_kv(k: Vec<f32>, v: Vec<f32>, n_kv: usize, hd: usize) -> Self {
        assert!(k.len() == v.len() && k.len().is_multiple_of(n_kv * hd));
        let len = k.len() / (n_kv * hd);
        Self {
            k,
            v,
            len,
            ..Self::new(n_kv, hd)
        }
    }
    /// Appends rows of `aux_dim` (fixing it on first use).
    pub(crate) fn aux_push(&mut self, rows: &[f32], dim: usize) {
        debug_assert!(self.aux_dim == 0 || self.aux_dim == dim);
        self.aux_dim = dim;
        let wanted = self.aux.len() + rows.len();
        if dim != 0 && wanted > self.aux.capacity() {
            // Positions in the auxiliary cache may be appended before
            // the K/V rows. Use its own length for the growth policy.
            // Below a single 256-position allocation keep small vectors.
            let need = wanted.div_ceil(dim);
            if need >= 256 {
                let room = kv_grow(self.aux.capacity() / dim, need, self.limit);
                Self::grow_buffer(&mut self.aux, room * dim, false);
            }
        }
        self.aux.extend_from_slice(rows);
    }
    /// The auxiliary rows of every cached position (`[len, aux_dim]`).
    pub(crate) fn aux(&self) -> &[f32] {
        &self.aux
    }
    /// Room for `rows` more positions, taken at once (a prompt's rows from a device come in
    /// chunks: one allocation instead of a reallocation per chunk), on huge pages where the
    /// system gives them on request (Linux with transparent huge pages in `madvise` mode: the
    /// first writes then fault a page per 2 MB, not per 4 KB, which took ~10 ms of a 512-token
    /// Qwen3-8B prompt on CUDA). As many as [`kv_grow`] gives: an eighth more than the prompt
    /// for the decode steps after it, not the next power of two.
    pub(crate) fn reserve(&mut self, rows: usize) {
        let room = self.room();
        // (Room past the limit is never used: a prompt's ahead stops there.)
        let need = (self.len + rows).min(self.limit.max(self.len + 1));
        if need >= room {
            self.take_room(kv_grow(room, need, self.limit), true);
        }
    }
    /// Room for `t` more positions before they are appended: [`kv_grow`]'s (a quarter more at
    /// least, so decode steps move the cache a logarithmic number of times), not the doubling
    /// `Vec` would make. (Not on huge pages, as before: a decode step's first write to a hinted
    /// page may wait for memory to be compacted, see `crate::huge_alloc::hinted`.)
    fn grow(&mut self, t: usize) {
        let room = self.room();
        if self.len + t > room {
            self.take_room(kv_grow(room, self.len + t, self.limit), false);
        }
    }
    /// Elements of its vectors a position takes (bytes for q8).
    fn pos_elems(&self) -> usize {
        if self.is_q8() {
            self.n_kv * crate::kv_q8::row_bytes(self.hd)
        } else {
            self.n_kv * self.hd
        }
    }
    /// Destinations for a snapshot's keys and values after both sizes have been checked.
    /// Leave the same spare room for decoding as a push of the restored rows would.
    pub(crate) fn restore_rows(&mut self, len: usize) -> KvRowsMut<'_> {
        debug_assert_eq!(self.len, 0);
        let n = len * self.pos_elems();
        let room = if self.room() < len {
            kv_grow(self.room(), len, self.limit) * self.pos_elems()
        } else {
            n
        };
        fn rows<T: Copy + Default>(v: &mut Vec<T>, n: usize, room: usize) -> &mut [T] {
            if v.capacity() < room {
                *v = vec![T::default(); room];
            }
            v.resize(n, T::default());
            v
        }
        self.len = len;
        match self.fmt {
            KvFmt::F16 => KvRowsMut::F16(rows(&mut self.kh, n, room), rows(&mut self.vh, n, room)),
            KvFmt::Q8 => KvRowsMut::Q8(rows(&mut self.kq, n, room), rows(&mut self.vq, n, room)),
            KvFmt::F32 => KvRowsMut::F32(rows(&mut self.k, n, room), rows(&mut self.v, n, room)),
        }
    }
    fn grow_buffer<T: Copy + Send + Sync>(b: &mut Vec<T>, want: usize, huge: bool) {
        if b.capacity() < want {
            if std::mem::size_of_val(&b[..]) >= PAR_MOVE_BYTES {
                // (A large cache moves into its new room over the thread pool: the system
                // allocator's move of a block it had not mapped on its own was one
                // thread's copy of every position, before the prompt's first step.)
                let mut nb = Vec::with_capacity(want);
                par_copy_into(&mut nb, b);
                *b = nb;
            } else {
                b.reserve_exact(want - b.len());
            }
            if huge {
                advise_huge(b);
            }
        }
    }
    /// Room for `pos` positions in all (on huge pages where the system gives them on request,
    /// with `huge`).
    fn take_room(&mut self, pos: usize, huge: bool) {
        let want = pos * self.pos_elems();
        match self.fmt {
            KvFmt::F16 => [&mut self.kh, &mut self.vh]
                .into_iter()
                .for_each(|b| Self::grow_buffer(b, want, huge)),
            KvFmt::Q8 => [&mut self.kq, &mut self.vq]
                .into_iter()
                .for_each(|b| Self::grow_buffer(b, want, huge)),
            _ => [&mut self.k, &mut self.v]
                .into_iter()
                .for_each(|b| Self::grow_buffer(b, want, huge)),
        }
    }
    /// Whether it is a cache [`LayerCache::new_fmt`] of these would be but for what it holds.
    pub(crate) fn same_shape(&self, n_kv: usize, hd: usize, fmt: KvFmt) -> bool {
        self.n_kv == n_kv && self.hd == hd && self.fmt == kv_fmt_for(fmt, hd) && self.aux_dim == 0
    }
    /// Positions the cache has room for without moving (0 for an empty row).
    pub(crate) fn room(&self) -> usize {
        let cap = match self.fmt {
            KvFmt::F16 => self.kh.capacity().min(self.vh.capacity()),
            KvFmt::Q8 => self.kq.capacity().min(self.vq.capacity()),
            _ => self.k.capacity().min(self.v.capacity()),
        };
        cap / self.pos_elems().max(1)
    }
    /// [`Self::push`] of `t` rows into each of several caches (a device step's keys and values of
    /// every layer), copied (into a half cache rounded, [`round_half`]; into a q8 one quantized,
    /// [`crate::kv_q8::quant_rows`]) in one parallel region over all of them. (CUDA only.)
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    pub(crate) fn push_all(items: &mut [(&mut LayerCache, &[f32], &[f32])], t: usize) {
        // When several sessions reach capacity together, stage() would
        // reallocate and copy each cache on the calling thread. Move the
        // smaller buffers concurrently. Buffers of PAR_MOVE_BYTES or
        // more already split their copies in grow_buffer().
        if t == 1 && items.len() >= 4 {
            let mut growing: Vec<_> = items
                .iter_mut()
                .filter(|(c, _, _)| c.len > 0 && c.len == c.room() && c.len * kv_row_bytes(c.fmt, c.n_kv, c.hd) < PAR_MOVE_BYTES / 2)
                .map(|(c, _, _)| &mut **c)
                .collect();
            // For narrow pools leave realloc its chance to grow in place.
            if growing.len() >= 4 && crate::pool::decode_threads(crate::pool::threads()) >= 4 {
                // Allocate and free on the caller's heap. On glibc the
                // workers may each have a separate arena, leaving the
                // blocks freed on the caller's heap unused for this step.
                // Only the copies run on the workers. Each batch keeps
                // less than 64 MiB of old keys and values live.
                fn move_rows<T: Copy>(src: &mut Vec<T>, dst: &mut Vec<T>) {
                    dst.extend_from_slice(src);
                    std::mem::swap(src, dst);
                }
                for batch in growing.chunks_mut(8) {
                    let jobs: Vec<_> = batch
                        .iter_mut()
                        .map(|c| {
                            let mut next = Self::new_fmt(c.n_kv, c.hd, c.fmt);
                            next.take_room(kv_grow(c.room(), c.len + 1, c.limit), false);
                            std::sync::Mutex::new((&mut **c, next))
                        })
                        .collect();
                    crate::pool::run(jobs.len(), &|i| {
                        let mut job = jobs[i].lock().unwrap();
                        let (c, next) = &mut *job;
                        move_rows(&mut c.k, &mut next.k);
                        move_rows(&mut c.v, &mut next.v);
                        move_rows(&mut c.kh, &mut next.kh);
                        move_rows(&mut c.vh, &mut next.vh);
                        move_rows(&mut c.kq, &mut next.kq);
                        move_rows(&mut c.vq, &mut next.vq);
                    });
                }
            }
        }
        const CHUNK: usize = 1 << 16;
        // (destination, source, length, format, head dimension) of every chunk of every copy.
        let mut jobs: Vec<(usize, usize, usize, KvFmt, usize)> = Vec::new();
        for (c, k, v) in items.iter_mut() {
            debug_assert_eq!(k.len(), t * c.n_kv * c.hd);
            let (dk, dv) = c.stage(t);
            let (fmt, hd) = (c.fmt, c.hd);
            // (q8: whole head rows a chunk, at their bytes.)
            let chunk = if fmt == KvFmt::Q8 { (CHUNK / hd).max(1) * hd } else { CHUNK };
            let dst_of = |a: usize| match fmt {
                KvFmt::F16 => a * 2,
                KvFmt::Q8 => a / hd * crate::kv_q8::row_bytes(hd),
                _ => a * 4,
            };
            for (d, src) in [(dk as usize, *k), (dv as usize, *v)] {
                for a in (0..src.len()).step_by(chunk) {
                    jobs.push((d + dst_of(a), src.as_ptr() as usize + a * 4, chunk.min(src.len() - a), fmt, hd));
                }
            }
        }
        crate::pool::run(jobs.len(), &|i| {
            let (d, s, n, fmt, hd) = jobs[i];
            // SAFETY: each job writes its own chunk of a staged spare capacity.
            unsafe {
                let src = std::slice::from_raw_parts(s as *const f32, n);
                match fmt {
                    KvFmt::F16 => round_half(std::slice::from_raw_parts_mut(d as *mut half::f16, n), src),
                    KvFmt::Q8 => crate::kv_q8::quant_rows(
                        std::slice::from_raw_parts_mut(d as *mut u8, n / hd * crate::kv_q8::row_bytes(hd)),
                        src,
                        hd,
                    ),
                    _ => std::ptr::copy_nonoverlapping(s as *const f32, d as *mut f32, n),
                }
            }
        });
        for (c, _, _) in items.iter_mut() {
            // SAFETY: every staged key and value was written above.
            unsafe { c.commit(t) };
        }
    }
    /// Room for `t` more positions, and where their keys and values go (the vectors' spare
    /// capacity: f32 values, half ones in a half cache, [`Self::is_half`], q8 head rows in a q8
    /// one): written by [`Self::commit`]'s caller before it is called, invisible until.
    // Used by the CUDA decode plans only.
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub(crate) fn stage(&mut self, t: usize) -> (*mut u8, *mut u8) {
        let n = t * self.pos_elems();
        self.grow(t);
        fn spare<T>(k: &mut Vec<T>, v: &mut Vec<T>, n: usize) -> (*mut u8, *mut u8) {
            k.reserve(n);
            v.reserve(n);
            (
                k.spare_capacity_mut().as_mut_ptr() as *mut u8,
                v.spare_capacity_mut().as_mut_ptr() as *mut u8,
            )
        }
        match self.fmt {
            KvFmt::F16 => spare(&mut self.kh, &mut self.vh, n),
            KvFmt::Q8 => spare(&mut self.kq, &mut self.vq, n),
            _ => spare(&mut self.k, &mut self.v, n),
        }
    }
    /// Takes the `t` positions [`Self::stage`] gave room for into the cache.
    ///
    /// # Safety
    /// Every key and value of them must have been written.
    // Used by the CUDA decode plans only.
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub(crate) unsafe fn commit(&mut self, t: usize) {
        let n = t * self.pos_elems();
        /// # Safety
        /// As `commit`'s.
        unsafe fn take<T>(k: &mut Vec<T>, v: &mut Vec<T>, n: usize) {
            debug_assert!(k.capacity() - k.len() >= n && v.capacity() - v.len() >= n);
            // SAFETY: the caller wrote them (staged room of at least n).
            unsafe {
                k.set_len(k.len() + n);
                v.set_len(v.len() + n);
            }
        }
        // SAFETY: as the caller promises.
        unsafe {
            match self.fmt {
                KvFmt::F16 => take(&mut self.kh, &mut self.vh, n),
                KvFmt::Q8 => take(&mut self.kq, &mut self.vq, n),
                _ => take(&mut self.k, &mut self.v, n),
            }
        }
        self.len += t;
    }
    pub(crate) fn push(&mut self, k: &[f32], v: &[f32], t: usize) {
        debug_assert_eq!(k.len(), t * self.n_kv * self.hd);
        self.grow(t);
        match self.fmt {
            KvFmt::F16 => {
                extend_half(&mut self.kh, k);
                extend_half(&mut self.vh, v);
            }
            KvFmt::Q8 => {
                crate::kv_q8::extend(&mut self.kq, k, self.hd);
                crate::kv_q8::extend(&mut self.vq, v, self.hd);
            }
            _ if k.len() >= 1 << 17 => {
                // A prefill chunk's rows (from a device): copied by all threads.
                par_extend(&mut self.k, k);
                par_extend(&mut self.v, v);
            }
            _ => {
                self.k.extend_from_slice(k);
                self.v.extend_from_slice(v);
            }
        }
        self.len += t;
    }
    /// [`Self::push`] of half rows (a device's half cache, a snapshot's), as they are into a
    /// half cache, widened by all threads into an f32 one, widened and quantized into a q8 one.
    pub(crate) fn push_f16(&mut self, k: &[half::f16], v: &[half::f16], t: usize) {
        debug_assert_eq!(k.len(), t * self.n_kv * self.hd);
        match self.fmt {
            KvFmt::F16 => {
                self.grow(t);
                self.kh.extend_from_slice(k);
                self.vh.extend_from_slice(v);
                self.len += t;
            }
            KvFmt::Q8 => {
                let wide = |h: &[half::f16]| {
                    let mut o = vec![0f32; h.len()];
                    half::slice::HalfFloatSliceExt::convert_to_f32_slice(h, &mut o);
                    o
                };
                self.push(&wide(k), &wide(v), t);
            }
            _ => {
                self.grow(t);
                par_extend_f16(&mut self.k, k);
                par_extend_f16(&mut self.v, v);
                self.len += t;
            }
        }
    }
    /// [`Self::push`] of q8 head rows (a device's q8 copy, a snapshot's): as they are into a q8
    /// cache, widened (exactly) into the others.
    pub(crate) fn push_q8(&mut self, k: &[u8], v: &[u8], t: usize) {
        debug_assert_eq!(k.len(), t * self.n_kv * crate::kv_q8::row_bytes(self.hd));
        if !self.is_q8() {
            let (wk, wv) = (crate::kv_q8::dequant_rows(k, self.hd), crate::kv_q8::dequant_rows(v, self.hd));
            return self.push(&wk, &wv, t);
        }
        self.grow(t);
        self.kq.extend_from_slice(k);
        self.vq.extend_from_slice(v);
        self.len += t;
    }
    #[inline(always)]
    pub fn k_at(&self, pos: usize, kvh: usize) -> &[f32] {
        debug_assert!(self.is_f32(), "a {:?} KV cache read as f32", self.fmt);
        let o = (pos * self.n_kv + kvh) * self.hd;
        &self.k[o..o + self.hd]
    }
    /// The keys of KV head `kvh` from position `pos` on: one every `n_kv * hd` values.
    #[inline(always)]
    pub fn k_from(&self, pos: usize, kvh: usize) -> &[f32] {
        assert!(self.is_f32(), "a {:?} KV cache read as f32", self.fmt);
        &self.k[(pos * self.n_kv + kvh) * self.hd..]
    }
    /// The values of KV head `kvh` from position `pos` on: one every `n_kv * hd` values.
    #[inline(always)]
    pub fn v_from(&self, pos: usize, kvh: usize) -> &[f32] {
        assert!(self.is_f32(), "a {:?} KV cache read as f32", self.fmt);
        &self.v[(pos * self.n_kv + kvh) * self.hd..]
    }
    #[inline(always)]
    pub fn v_at(&self, pos: usize, kvh: usize) -> &[f32] {
        debug_assert!(self.is_f32(), "a {:?} KV cache read as f32", self.fmt);
        let o = (pos * self.n_kv + kvh) * self.hd;
        &self.v[o..o + self.hd]
    }
    /// All cached keys and values (`[len, n_kv, hd]` each), of an f32 cache.
    pub fn data(&self) -> (&[f32], &[f32]) {
        assert!(self.is_f32(), "a {:?} KV cache read as f32", self.fmt);
        (&self.k, &self.v)
    }
    /// All cached keys and values (`[len, n_kv, hd]` each), of a half cache.
    pub(crate) fn data_half(&self) -> (&[half::f16], &[half::f16]) {
        assert!(self.is_half(), "a {:?} KV cache read as half", self.fmt);
        (&self.kh, &self.vh)
    }
    /// All cached keys and values (`[len, n_kv]` q8 head rows each), of a q8 cache.
    pub(crate) fn data_q8(&self) -> (&[u8], &[u8]) {
        assert!(self.is_q8(), "a {:?} KV cache read as q8", self.fmt);
        (&self.kq, &self.vq)
    }
    /// The key (`keys`) or value row of KV head `kvh` at position `pos` into `o`, as f32.
    pub(crate) fn row_into(&self, pos: usize, kvh: usize, keys: bool, o: &mut [f32]) {
        let at = (pos * self.n_kv + kvh) * self.hd..(pos * self.n_kv + kvh + 1) * self.hd;
        match (self.fmt, keys) {
            (KvFmt::F16, true) => half::slice::HalfFloatSliceExt::convert_to_f32_slice(&self.kh[at], o),
            (KvFmt::F16, false) => half::slice::HalfFloatSliceExt::convert_to_f32_slice(&self.vh[at], o),
            (KvFmt::Q8, _) => {
                let q = self.view_q8();
                crate::kv_q8::dequant_row(if keys { q.k_row(pos, kvh) } else { q.v_row(pos, kvh) }, self.hd, o)
            }
            (_, true) => o.copy_from_slice(&self.k[at]),
            (_, false) => o.copy_from_slice(&self.v[at]),
        }
    }
}

// Only the CUDA and Metal decode plans need these views. The Intel
// macOS slice of the universal binary builds with GPU support but has
// neither backend.
#[cfg(any(
    test,
    all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))),
    all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")
))]
impl LayerCache {
    /// [`Self::set_limit`]'s positions.
    pub(crate) fn limit(&self) -> usize {
        self.limit
    }
    /// The keys and values of positions `from..to` as f32 (widened from a half or q8 cache).
    pub(crate) fn rows_f32(&self, from: usize, to: usize) -> (std::borrow::Cow<'_, [f32]>, std::borrow::Cow<'_, [f32]>) {
        let r = from * self.n_kv * self.hd..to * self.n_kv * self.hd;
        match self.fmt {
            KvFmt::F16 => {
                let wide = |h: &[half::f16]| {
                    let mut o = vec![0f32; h.len()];
                    half::slice::HalfFloatSliceExt::convert_to_f32_slice(h, &mut o);
                    std::borrow::Cow::Owned(o)
                };
                (wide(&self.kh[r.clone()]), wide(&self.vh[r]))
            }
            KvFmt::Q8 => {
                let pe = self.pos_elems();
                let wide = |q: &[u8]| std::borrow::Cow::Owned(crate::kv_q8::dequant_rows(&q[from * pe..to * pe], self.hd));
                (wide(&self.kq), wide(&self.vq))
            }
            _ => (self.k[r.clone()].into(), self.v[r].into()),
        }
    }
}

impl LayerCache {
    /// Overwrites the value row of KV head `kvh` at cached position `pos` (a device copy then
    /// syncs again from there).
    pub(crate) fn set_v(&mut self, pos: usize, kvh: usize, row: &[f32]) {
        assert!(self.is_f32(), "a {:?} KV cache written as f32", self.fmt);
        let o = (pos * self.n_kv + kvh) * self.hd;
        self.v[o..o + self.hd].copy_from_slice(row);
        self.kept = self.kept.min(pos);
    }
    pub(crate) fn truncate(&mut self, len: usize) {
        self.kept = self.kept.min(len);
        self.kept_k = self.kept_k.min(len);
        if len < self.len {
            self.k.truncate(len * self.n_kv * self.hd);
            self.v.truncate(len * self.n_kv * self.hd);
            self.kh.truncate(len * self.n_kv * self.hd);
            self.vh.truncate(len * self.n_kv * self.hd);
            let pq = self.n_kv * crate::kv_q8::row_bytes(self.hd);
            self.kq.truncate(len * pq);
            self.vq.truncate(len * pq);
            self.len = len;
        }
        self.aux.truncate(len * self.aux_dim);
    }
}

#[cfg(test)]
mod dev_slot_tests {
    use super::DevSlot;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Counted(Arc<AtomicUsize>);
    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A weight's device copy: kept once made (a second one freed), freed by a reset, made
    /// again after it, freed with the slot.
    #[test]
    fn a_device_copy_is_kept_until_released() {
        let freed = Arc::new(AtomicUsize::new(0));
        let copy = || Some(Box::new(Counted(freed.clone())) as crate::gpu::DeviceWeight);
        let s = DevSlot::default();
        assert!(s.get().is_none());
        assert!(s.get_or_init(copy()).is_some());
        assert!(s.get_or_init(copy()).is_some());
        assert_eq!(freed.load(Ordering::Relaxed), 1, "the second copy");
        // SAFETY: no reference from the slot is in use.
        assert!(unsafe { s.reset() });
        assert_eq!(freed.load(Ordering::Relaxed), 2, "the copy reset");
        assert!(s.get().is_none());
        // SAFETY: as above.
        assert!(!unsafe { s.reset() });
        assert!(s.get_or_init(None).is_none());
        // SAFETY: as above.
        assert!(!unsafe { s.reset() }, "a slot that took no copy frees none");
        assert!(s.get_or_init(copy()).is_some());
        drop(s);
        assert_eq!(freed.load(Ordering::Relaxed), 3, "the copy, with its slot");
    }
}

#[cfg(test)]
mod room_tests {
    use super::{KvFmt, LayerCache, kv_grow};

    /// A prompt takes room for an eighth more than its positions, not the next power of two
    /// (33,000 positions: 37,376, not 65,536); decoding past it moves the cache a few times
    /// (a quarter more each), not once per token, and the rows stay what was pushed.
    #[test]
    fn room_is_bounded_and_amortized() {
        let any = usize::MAX;
        assert_eq!(kv_grow(0, 33_000, any), 37_376);
        assert_eq!(kv_grow(0, 4_100, any), 4_864);
        assert_eq!(kv_grow(0, 1, any), 256);
        assert_eq!(kv_grow(1024, 1000, any), 1024);
        assert_eq!(kv_grow(1024, 1024, any), 1280);
        // At most the context length, but for positions past it.
        assert_eq!(kv_grow(0, 131_072, 131_072), 131_072);
        assert_eq!(kv_grow(0, 120_000, 131_072), 131_072);
        assert_eq!(kv_grow(0, 4_100, 131_072), 4_864);
        assert_eq!(kv_grow(131_072, 131_073, 131_072), 163_840);
        let (n_kv, hd) = (2, 4);
        let row = n_kv * hd;
        let mut c = LayerCache::new(n_kv, hd);
        c.reserve(4_100);
        assert_eq!(c.room(), 4_864);
        let mut moves = 0;
        let mut at = c.k_from(0, 0).as_ptr();
        for p in 0..20_000usize {
            let k: Vec<f32> = (0..row).map(|i| (p * row + i) as f32).collect();
            c.push(&k, &k, 1);
            let now = c.k_from(0, 0).as_ptr();
            moves += usize::from(now != at);
            at = now;
            assert!(
                c.room() <= (c.len + c.len / 4 + 256).next_multiple_of(256).max(4_864),
                "{} for {}",
                c.room(),
                c.len
            );
        }
        assert!(moves <= 8, "{moves} moves");
        for p in [0, 4_863, 4_864, 19_999] {
            assert_eq!(c.k_at(p, 1)[3], (p * row + 7) as f32);
        }
        let mut h = LayerCache::new_with(n_kv, hd, true);
        h.reserve(33_000);
        assert_eq!(h.room(), 37_376);
    }

    #[test]
    fn indexer_cache_leaves_decode_room_and_preserves_rows() {
        let (dim, n) = (8, 131_072);
        let mut c = LayerCache::new(1, 1);
        c.set_limit(140_000);
        let keys: Vec<_> = (0..(n + 1) * dim).map(|i| i as f32).collect();
        for block in keys[..n * dim].chunks(512 * dim) {
            c.aux_push(block, dim);
        }
        assert_eq!(c.aux_dim, dim);
        assert_eq!(c.aux.capacity() / dim, 140_000);
        let at = c.aux().as_ptr();
        c.aux_push(&keys[n * dim..], dim);
        assert_eq!(c.aux().as_ptr(), at);
        assert_eq!(c.aux(), keys);
        c.truncate(71);
        c.aux_push(&keys[71 * dim..1025 * dim], dim);
        assert_eq!(c.aux(), &keys[..1025 * dim]);
        // Nano appends 512 rows per chunk. At the old doubling
        // boundary the first decoded row still fits in this buffer.
        let mut long = LayerCache::new(1, 1);
        for block in keys[..262_144].chunks(512) {
            long.aux_push(block, 1);
        }
        assert_eq!(long.aux.capacity(), 284_160);
        let at = long.aux().as_ptr();
        long.aux_push(&[1.], 1);
        assert_eq!(long.aux().as_ptr(), at);
        assert_eq!(&long.aux()[..262_144], &keys[..262_144]);
        // A snapshot can restore all the auxiliary rows in one call.
        let mut restored = LayerCache::new(1, 1);
        restored.aux_push(&keys[..n * dim], dim);
        assert_eq!(restored.aux.capacity() / dim, kv_grow(0, n, usize::MAX));
        assert_eq!(restored.aux(), &keys[..n * dim]);
    }

    /// Half caches go into snapshots as their bits and come back the same; an f32 snapshot (an
    /// older one) loads into a half cache rounded as the devices round (clamped to half's
    /// range), and a half one into an f32 cache widened exactly. Rows staged for a device step
    /// (`push_all`'s path) hold what `push` would.
    #[test]
    fn half_caches_save_restore_and_stage() {
        use crate::snapshot::{SnapReader, SnapWriter, read_kv, write_kv};
        let (n_kv, hd, n) = (2, 8, 37);
        let k: Vec<f32> = (0..n * n_kv * hd).map(|i| ((i * 7919) % 1000) as f32 * 0.0137 - 6.0).collect();
        let mut v: Vec<f32> = k.iter().map(|x| x * 1.7 + 0.3).collect();
        v[5] = 1e6;
        v[6] = -1e6;
        v[7] = f32::NAN;
        let round = |x: &[f32]| -> Vec<u16> {
            x.iter()
                .map(|&x| half::f16::from_f32(if x.is_nan() { -65504.0 } else { x.clamp(-65504.0, 65504.0) }).to_bits())
                .collect()
        };
        let bits = |c: &LayerCache| -> (Vec<u16>, Vec<u16>) {
            let (k, v) = c.data_half();
            (k.iter().map(|x| x.to_bits()).collect(), v.iter().map(|x| x.to_bits()).collect())
        };
        let mut h = LayerCache::new_with(n_kv, hd, true);
        h.push(&k, &v, n);
        assert_eq!(bits(&h), (round(&k), round(&v)));
        let mut f = LayerCache::new(n_kv, hd);
        f.push(&k, &v, n);
        let snap = |c: &LayerCache| -> std::sync::Arc<[u8]> {
            let mut w = SnapWriter::new(Vec::new()).unwrap();
            write_kv(&mut w, "kv", c).unwrap();
            w.finish(serde_json::json!({})).unwrap().0.into()
        };
        let load = |bytes: &std::sync::Arc<[u8]>, half: bool| {
            let mut r = SnapReader::from_bytes(bytes.clone()).unwrap();
            let mut c = LayerCache::new_with(n_kv, hd, half);
            read_kv(&mut r, "kv", &mut c, n).unwrap();
            r.finish().unwrap();
            c
        };
        let (hs, fs) = (snap(&h), snap(&f));
        assert!(hs.len() < fs.len() * 6 / 10, "{} vs {}", hs.len(), fs.len());
        assert_eq!(bits(&load(&hs, true)), bits(&h));
        assert_eq!(bits(&load(&fs, true)), bits(&h));
        let wide = load(&hs, false);
        let (wk, _) = wide.data();
        let (hk, _) = h.rows_f32(0, h.len);
        assert!(!wide.is_half() && wk.iter().map(|x| x.to_bits()).eq(hk.iter().map(|x| x.to_bits())));
        let back = load(&fs, false);
        assert_eq!(back.data().0, &k[..]);
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        {
            let mut a = LayerCache::new_with(n_kv, hd, true);
            let mut b = LayerCache::new(n_kv, hd);
            let r = n_kv * hd;
            for p in 0..n {
                LayerCache::push_all(
                    &mut [
                        (&mut a, &k[p * r..(p + 1) * r], &v[p * r..(p + 1) * r]),
                        (&mut b, &k[p * r..(p + 1) * r], &v[p * r..(p + 1) * r]),
                    ],
                    1,
                );
            }
            assert_eq!(bits(&a), bits(&h));
            let fb = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert!(fb(b.data().0) == fb(f.data().0) && fb(b.data().1) == fb(f.data().1));
        }
    }

    /// q8 caches: rows quantized as [`crate::kv_q8::quant_rows`] whichever way they come (a
    /// push, a device step's staged copy, f32 or q8 snapshot sections), room by their bytes, cut
    /// back by positions; snapshots of q8 rows are refused by other kinds (counted as widened),
    /// f32 ones load into q8 caches quantized, half ones are refused by q8 caches.
    #[test]
    fn q8_caches_save_restore_and_stage() {
        use crate::snapshot::{SnapReader, SnapWriter, read_kv, write_kv};
        let (n_kv, hd, n) = (2, 64, 37);
        let rb = crate::kv_q8::row_bytes(hd);
        let k: Vec<f32> = (0..n * n_kv * hd).map(|i| ((i * 7919) % 1000) as f32 * 0.0137 - 6.0).collect();
        let v: Vec<f32> = k.iter().map(|x| x * 1.7 + 0.3).collect();
        let mut want = (vec![0u8; n * n_kv * rb], vec![0u8; n * n_kv * rb]);
        crate::kv_q8::quant_rows(&mut want.0, &k, hd);
        crate::kv_q8::quant_rows(&mut want.1, &v, hd);
        let bytes = |c: &LayerCache| -> (Vec<u8>, Vec<u8>) {
            let (k, v) = c.data_q8();
            (k.to_vec(), v.to_vec())
        };
        let mut q = LayerCache::new_fmt(n_kv, hd, KvFmt::Q8);
        q.reserve(n);
        assert_eq!(q.room(), 256);
        assert!(q.heap_bytes() >= 2 * 256 * n_kv * rb && q.heap_bytes() < 2 * 256 * n_kv * hd * 2);
        q.push(&k, &v, n);
        assert_eq!(bytes(&q), want);
        // Head rows that are not whole blocks of 32: half rows.
        assert!(LayerCache::new_fmt(n_kv, 72, KvFmt::Q8).is_half());
        let snap = |c: &LayerCache| -> std::sync::Arc<[u8]> {
            let mut w = SnapWriter::new(Vec::new()).unwrap();
            write_kv(&mut w, "kv", c).unwrap();
            w.finish(serde_json::json!({})).unwrap().0.into()
        };
        let load = |bytes: &std::sync::Arc<[u8]>, fmt: KvFmt| {
            let mut r = SnapReader::from_bytes(bytes.clone()).unwrap();
            let mut c = LayerCache::new_fmt(n_kv, hd, fmt);
            read_kv(&mut r, "kv", &mut c, n).unwrap();
            let widened = r.kv_widened();
            let prec = r.kv_precision().map(str::to_string);
            r.finish().unwrap();
            (c, widened, prec)
        };
        let mut f = LayerCache::new(n_kv, hd);
        f.push(&k, &v, n);
        let mut h = LayerCache::new_fmt(n_kv, hd, KvFmt::F16);
        h.push(&k, &v, n);
        let (qs, fs, hs) = (snap(&q), snap(&f), snap(&h));
        assert!(qs.len() < hs.len() * 6 / 10, "{} vs {}", qs.len(), hs.len());
        let (back, wid, prec) = load(&qs, KvFmt::Q8);
        assert_eq!((bytes(&back), wid, prec.as_deref()), (want.clone(), 0, Some("q8")));
        let (back, wid, _) = load(&fs, KvFmt::Q8);
        assert_eq!((bytes(&back), wid), (want.clone(), 0));
        assert_eq!(load(&hs, KvFmt::Q8).1, 1);
        let (wide, wid, _) = load(&qs, KvFmt::F32);
        assert_eq!(wid, 1);
        assert_eq!(wide.data().0, &q.rows_f32(0, n).0[..]);
        assert_eq!(load(&qs, KvFmt::F16).1, 1);
        let mut c = q.clone();
        c.truncate(5);
        assert_eq!(c.data_q8().0, &want.0[..5 * n_kv * rb]);
        let mut row = vec![0f32; hd];
        c.row_into(4, 1, false, &mut row);
        assert_eq!(row, &c.rows_f32(4, 5).1[hd..]);
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        {
            let mut a = LayerCache::new_fmt(n_kv, hd, KvFmt::Q8);
            let r = n_kv * hd;
            for p in (0..n).step_by(5) {
                let e = (p + 5).min(n);
                LayerCache::push_all(&mut [(&mut a, &k[p * r..e * r], &v[p * r..e * r])], e - p);
            }
            assert_eq!(bytes(&a), want);
            let mut b = LayerCache::new_fmt(n_kv, hd, KvFmt::Q8);
            b.push_q8(&want.0, &want.1, n);
            assert_eq!(bytes(&b), want);
        }
    }

    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    #[test]
    fn device_row_growth_preserves_mixed_caches() {
        let (n, hd) = (256, 64);
        let k: Vec<_> = (0..(n + 1) * hd).map(|i| (i % 97) as f32 * 0.023 - 1.25).collect();
        let v: Vec<_> = k.iter().map(|x| 3.0 * x - 0.3).collect();
        let mut caches: Vec<_> = (0..21)
            .map(|i| {
                let mut c = LayerCache::new_fmt(1, hd, [KvFmt::F32, KvFmt::F16, KvFmt::Q8][i % 3]);
                c.set_limit(300);
                c.push(&k[..192 * hd], &v[..192 * hd], 192);
                c.push(&k[192 * hd..n * hd], &v[192 * hd..n * hd], n - 192);
                assert_eq!(c.room(), n);
                // Some rows already have space for the next step.
                if i % 4 == 0 {
                    c.reserve(1);
                }
                c
            })
            .collect();
        let mut expected = caches.clone();
        let mut rows: Vec<_> = caches
            .iter_mut()
            .enumerate()
            .map(|(i, c)| {
                let start = (n - i) * hd;
                let (a, b) = (&k[start..start + hd], &v[start..start + hd]);
                expected[i].push(a, b, 1);
                (c, a, b)
            })
            .collect();
        LayerCache::push_all(&mut rows, 1);
        for (c, reference) in caches.iter().zip(expected) {
            assert_eq!((c.len, c.room()), (n + 1, 300));
            assert_eq!((&c.k, &c.v), (&reference.k, &reference.v));
            assert_eq!((&c.kh, &c.vh), (&reference.kh, &reference.vh));
            assert_eq!((&c.kq, &c.vq), (&reference.kq, &reference.vq));
        }
    }

    /// A cache of a model with a context of 5,000 positions takes no room past it for a prompt
    /// (and its positions ahead) or for decoding, and still holds positions pushed past it.
    #[test]
    fn room_stops_at_the_context_length() {
        let (n_kv, hd) = (1, 4);
        let mut c = LayerCache::new(n_kv, hd);
        c.set_limit(5_000);
        c.reserve(4_900 + 512);
        assert_eq!(c.room(), 5_000);
        let row = vec![1f32; n_kv * hd];
        for _ in 0..4_999 {
            c.push(&row, &row, 1);
        }
        assert_eq!(c.room(), 5_000);
        c.push(&row, &row, 1);
        c.push(&row, &row, 1);
        assert_eq!(c.len, 5_001);
        assert_eq!(c.room(), 6_400);
        let mut d = LayerCache::new(n_kv, hd);
        d.set_limit(5_000);
        for _ in 0..4_990 {
            d.push(&row, &row, 1);
        }
        assert!(d.room() <= 5_000, "{}", d.room());
    }
}

/// Mutable decoding state: KV caches and the current position.
#[derive(Clone)]
pub struct Session {
    caches: Vec<Option<LayerCache>>,
    /// Device state of GPU decoding (KV cache copies).
    gpu: crate::gpu::decode::Slot,
    pub pos: usize,
    /// Runtime interventions ([`crate::intervene`]).
    pub iv: crate::intervene::State,
    /// Layers whose output (the residual stream after the layer, before the final norm, as
    /// transformers' `hidden_states[l + 1]`) the next CPU forward passes record into
    /// `captured`.
    pub capture: Vec<usize>,
    /// `(layer, [t, hidden])` recorded for `capture`, in pass order.
    pub captured: Vec<(usize, Vec<f32>)>,
}

impl Session {
    /// The device state of GPU decoding (the KV cache copies).
    pub(crate) fn gpu_slot(&mut self) -> &mut crate::gpu::decode::Slot {
        &mut self.gpu
    }

    /// Bytes of memory its caches hold (host and device copies).
    pub fn cache_bytes(&self) -> usize {
        self.caches.iter().flatten().map(LayerCache::heap_bytes).sum::<usize>() + self.gpu.bytes()
    }

    /// Drops cached positions at or beyond `pos` (rewinding after rejected speculative tokens).
    pub fn truncate(&mut self, pos: usize) {
        for c in self.caches.iter_mut().flatten() {
            c.truncate(pos);
        }
        self.pos = self.pos.min(pos);
    }

    /// The KV cache owned by `layer` (which must not be a KV-sharing layer).
    pub fn cache(&self, layer: usize) -> &LayerCache {
        self.caches[layer].as_ref().expect("layer has no own KV cache")
    }
}

impl<'a> Model<'a> {
    pub fn load(cfg: TextConfig, files: &'a ModelFiles, quant: Quant) -> Result<Self> {
        let quant = Quant::stored(files).unwrap_or(quant);
        // (`_packed`: Muse Glimmer's INT4 release.)
        let has =
            |n: &str| files.has(n) || files.has(&format!("{n}.q8")) || files.has(&format!("{n}.q4")) || files.has(&format!("{n}_packed"));
        let prefix = if has("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else if has("language_model.model.embed_tokens.weight") {
            // (transformers before 4.52 saved Gemma 3's multimodal checkpoints so: Google's
            // gemma-3-4b-it / 12b / 27b and their copies.)
            "language_model.model."
        } else if has("model.embed_tokens.weight") {
            "model."
        } else if has("embed_tokens.weight") {
            "" // a bare text model (embedding checkpoints)
        } else {
            bail!("cannot find embed_tokens in checkpoint");
        };
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let nl = cfg.num_hidden_layers;
        let p = cfg.hidden_size_per_layer_input;

        // A streamed linear weight: borrowed bf16 or quantized on load.
        let ora = cfg.glimmer && files.has(crate::glimmer::ora::SIGNS);
        let project = |name: &str, n_out, n_in, q| {
            if ora {
                crate::glimmer::ora::linear(files, name, n_out, n_in, q)
            } else {
                load_lin(files, name, n_out, n_in, q)
            }
        };
        let lin_with = |name: &str, n_out: usize, n_in: usize, q: Quant| project(&format!("{prefix}{name}"), n_out, n_in, q);
        let lin = |name: &str, n_out: usize, n_in: usize| lin_with(name, n_out, n_in, quant);
        // The PLE projection feeds every layer directly: keep it at Q8 under Q4. The LM head follows
        // OXINFER_HEAD_Q8=1 (Q8) or defaults to the model precision.
        let hi_quant = if quant == Quant::Q4 { Quant::Q8 } else { quant };
        let head_quant = if quant == Quant::Q4 && std::env::var("OXINFER_HEAD_Q8").is_ok() {
            Quant::Q8
        } else {
            quant
        };

        // Tied: lookups and the LM head read the same tensor (one copy in a pre-quantized file).
        let embed_name = format!("{prefix}embed_tokens.weight");
        let embed = if ora {
            crate::glimmer::ora::embedding(files, &embed_name, cfg.vocab_size, h)?
        } else {
            Table::load(files, &embed_name, cfg.vocab_size, h, head_quant)?
        };
        // (Muse Glimmer: a head of its own, beside the model; a Gemma 3 GGUF file may carry
        // one, `output.weight`.)
        let head = if cfg.glimmer || (cfg.gemma3_gguf && files.has("lm_head.weight")) {
            project("lm_head.weight", cfg.vocab_size, h, head_quant)?
        } else {
            lin_with("embed_tokens.weight", cfg.vocab_size, h, head_quant)?
        };
        // Norm weights in f32 straight from the file (fp32 checkpoints keep their precision).
        let nw_off = |name: &str, shape: &[usize], off: f32| -> Result<Vec<f32>> {
            let full = format!("{prefix}{name}");
            let info = files.info(&full).with_context(|| format!("missing tensor {full}"))?;
            if info.shape != shape {
                bail!("tensor {full} has shape {:?}, expected {:?}", info.shape, shape);
            }
            Ok(files.f32(&full)?.into_iter().map(|v| off + v).collect())
        };
        let off = cfg.norm_offset();
        let nw = |name: &str, shape: &[usize]| nw_off(name, shape, off);
        // (Muse Glimmer's final norm has a plain gain.)
        let final_norm = nw_off("norm.weight", &[h], if cfg.glimmer { 0.0 } else { off })?;
        // Muse Glimmer's query and key norms have no gain: the queries' is `qk_scale_factor`
        // (a GGUF file stores both).
        let qk_norm = |name: &str, hd: usize, q: bool| -> Result<Vec<f32>> {
            if cfg.glimmer && !files.has(&format!("{prefix}{name}")) {
                return Ok(vec![if q { cfg.qk_scale_factor.unwrap_or(1.0) as f32 } else { 1.0 }; hd]);
            }
            nw(name, &[hd])
        };
        let ple = if cfg.has_ple() {
            Some(PleGlobal {
                embed: Table::load(
                    files,
                    &format!("{prefix}embed_tokens_per_layer.weight"),
                    cfg.vocab_size_per_layer_input,
                    nl * p,
                    table_quant(quant),
                )?,
                proj: lin_with("per_layer_model_projection.weight", nl * p, h, hi_quant)?,
                norm: nw("per_layer_projection_norm.weight", &[p])?,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let lp = format!("layers.{l}.");
            let gl = |n: &str, n_out: usize, n_in: usize| lin(&format!("{lp}{n}"), n_out, n_in);
            let sliding = cfg.is_sliding(l);
            let hd = cfg.layer_head_dim(l);
            let n_kv = cfg.layer_n_kv(l);
            let own_kv = !cfg.is_kv_shared(l);
            let k_eq_v = cfg.layer_k_eq_v(l);
            let inter = cfg.layer_intermediate(l);
            let (k, v, k_norm) = if own_kv {
                (
                    Some(gl("self_attn.k_proj.weight", n_kv * hd, h)?),
                    if k_eq_v {
                        None
                    } else {
                        Some(gl("self_attn.v_proj.weight", n_kv * hd, h)?)
                    },
                    Some(qk_norm(&format!("{lp}self_attn.k_norm.weight"), hd, false)?),
                )
            } else {
                (None, None, None)
            };
            let ple_l = if cfg.has_ple() {
                Some(PleLayer {
                    gate: gl("per_layer_input_gate.weight", p, h)?,
                    proj: gl("per_layer_projection.weight", h, p)?,
                    norm: nw(&format!("{lp}post_per_layer_input_norm.weight"), &[h])?,
                })
            } else {
                None
            };
            let ls = format!("{prefix}{lp}layer_scalar");
            let layer_scalar = if files.has(&ls) {
                files.f32(&ls)?.first().copied().unwrap_or(1.0)
            } else {
                1.0
            };
            let moe = match cfg.moe() {
                Some((n_exp, top_k, mi)) => {
                    let proj = nw(&format!("{lp}router.proj.weight"), &[n_exp, h])?;
                    let scale = nw(&format!("{lp}router.scale"), &[h])?;
                    let c = (h as f32).powf(-0.5);
                    let mut router = proj;
                    for row in router.chunks_mut(h) {
                        for (w, s) in row.iter_mut().zip(&scale) {
                            *w *= s * c;
                        }
                    }
                    Some(GemmaMoe {
                        router,
                        per_expert_scale: nw(&format!("{lp}router.per_expert_scale"), &[n_exp])?,
                        ln_post_dense: nw(&format!("{lp}post_feedforward_layernorm_1.weight"), &[h])?,
                        ln_pre: nw(&format!("{lp}pre_feedforward_layernorm_2.weight"), &[h])?,
                        ln_post: nw(&format!("{lp}post_feedforward_layernorm_2.weight"), &[h])?,
                        experts: crate::moe::Experts::load(
                            files,
                            &format!("{prefix}{lp}experts."),
                            n_exp,
                            top_k,
                            mi,
                            h,
                            quant,
                            crate::moe::Act::GeluTanh,
                        )?,
                    })
                }
                None => None,
            };
            layers.push(Layer {
                sliding,
                hd,
                n_kv,
                kv_src: cfg.kv_source(l),
                own_kv,
                k_eq_v,
                inter,
                q: gl("self_attn.q_proj.weight", nh * hd, h)?,
                k,
                v,
                o: gl("self_attn.o_proj.weight", h, nh * hd)?,
                q_norm: qk_norm(&format!("{lp}self_attn.q_norm.weight"), hd, true)?,
                k_norm,
                ln_in: nw(&format!("{lp}input_layernorm.weight"), &[h])?,
                ln_post_attn: nw(&format!("{lp}post_attention_layernorm.weight"), &[h])?,
                ln_pre_ffn: nw(&format!("{lp}pre_feedforward_layernorm.weight"), &[h])?,
                ln_post_ffn: nw(&format!("{lp}post_feedforward_layernorm.weight"), &[h])?,
                gate: gl("mlp.gate_proj.weight", inter, h)?,
                up: gl("mlp.up_proj.weight", inter, h)?,
                down: gl("mlp.down_proj.weight", h, inter)?,
                attn_gate: if cfg.glimmer {
                    Some(gl("self_attn.gate_proj.weight", nh * hd, h)?)
                } else {
                    None
                },
                act_scale: if cfg.glimmer {
                    crate::glimmer::act_scales(files, &format!("{prefix}{lp}"), h, inter)?
                } else {
                    None
                },
                ple: ple_l,
                moe,
                layer_scalar,
            });
        }

        let rs = cfg.rope_spec(true);
        let rf = cfg.rope_spec(false);
        let scaled = |mut f: Vec<f32>, factor: f64| {
            f.iter_mut().for_each(|v| *v /= factor as f32);
            f
        };
        let inv_freq_sliding = scaled(rope_inv_freq(cfg.head_dim, rs.theta, rs.proportion), rs.factor);
        let mut inv_freq_full = scaled(rope_inv_freq(cfg.global_head_dim, rf.theta, rf.proportion), rf.factor);
        if cfg.v_norm() && files.has("rope_freqs") {
            // GGUF: llama.cpp rotates the whole global head, dividing each frequency by
            // `rope_freqs` (proportional RoPE: 1 for the rotated pairs, huge for the others).
            let ff = files.f32("rope_freqs")?;
            let base = rope_inv_freq(cfg.global_head_dim, rf.theta, 1.0);
            if ff.len() != base.len() {
                bail!("rope_freqs has {} entries, expected {}", ff.len(), base.len());
            }
            inv_freq_full = base.iter().zip(&ff).map(|(b, f)| if *f > 1e6 { 0.0 } else { b / f }).collect();
        }

        let (mut act_planes, mut prompt_gemm) = (default_act_planes(&cfg), default_prompt_gemm(&cfg));
        // MLPs that read quantized activations (Muse Glimmer's NVFP4 release) turn a rounding
        // of a product into another code of the next quantizer: the decode kernels' products
        // in three planes, which are the float products' to the last bits.
        // (Whatever a dense model's own planes are; `OXINFER_GEMMA_ACT_PLANES` alone sets others.)
        let quantized_inputs = layers.iter().any(|l| l.act_scale.is_some());
        if quantized_inputs && std::env::var_os("OXINFER_GEMMA_ACT_PLANES").is_none() {
            act_planes = Some((crate::quant::ActPlanes::all(MOE_DECODE_PLANES), MOE_DECODE_PLANES));
            // (The prompt's products likewise: as for routed experts.)
            prompt_gemm = prompt_gemm.or_else(|| Some(crate::kernels::routed_prompt_gemm()));
            // Said at load when a switch moved the prompt's passes from the device's plans.
            if crate::gpu::active().is_some_and(|b| b.name() == "metal") {
                match metal_quantized_products() {
                    QuantizedProducts::Half => {}
                    QuantizedProducts::Cpu => {
                        eprintln!("[metal: OXINFER_METAL_NVFP4_PRODUCTS=cpu: this model's prompt passes send the device nothing]")
                    }
                    QuantizedProducts::Float32 => eprintln!(
                        "[metal: OXINFER_METAL_NVFP4_PRODUCTS=float32: this model's prompt passes are host passes with the device's float32 products, slower than its plans]"
                    ),
                }
            }
        }
        Ok(Self {
            cfg,
            quant,
            embed,
            head,
            ple,
            layers,
            final_norm,
            inv_freq_sliding,
            inv_freq_full,
            stream: None,
            kv_half: None,
            gpu_plans: Default::default(),
            hybrid: Default::default(),
            stream_choice: Default::default(),
            act_planes,
            prompt_gemm,
        })
    }

    /// Forgets the compiled GPU plans (built again on their next use): after the set of
    /// attached adapters changed, since the plans hold their side paths.
    pub(crate) fn reset_gpu_plans(&mut self) {
        self.gpu_plans = Default::default();
        self.hybrid = Default::default();
    }

    /// Attaches the modules of a runtime LoRA adapter (see `crate::lora`) to the attention and
    /// MLP projections, the routed experts (26B-A4B), the token embedding and the LM head, by
    /// Hugging Face module name. Returns the number patched.
    pub fn attach_lora(&mut self, ad: &mut crate::lora::LoraAdapter) -> Result<usize> {
        let (h, nh) = (self.cfg.hidden_size, self.cfg.num_attention_heads);
        if let Some(d) = ad.take_embed(self.cfg.vocab_size, h)? {
            self.embed.add_lora(d);
        }
        for (l, layer) in self.layers.iter_mut().enumerate() {
            if let Some(m) = &mut layer.moe {
                ad.attach_experts(&mut m.experts, &format!("layers.{l}.experts"), h)?;
            }
        }
        let mut set = |lin: &mut Lin<'a>, name: String, n_out: usize, n_in: usize| ad.attach(lin, &name, n_out, n_in, None, None);
        for (l, layer) in self.layers.iter_mut().enumerate() {
            let p = format!("layers.{l}.");
            let (hd, kv, inter) = (layer.hd, layer.n_kv * layer.hd, layer.inter);
            set(&mut layer.q, format!("{p}self_attn.q_proj"), nh * hd, h)?;
            if let Some(k) = &mut layer.k {
                set(k, format!("{p}self_attn.k_proj"), kv, h)?;
            }
            if let Some(v) = &mut layer.v {
                set(v, format!("{p}self_attn.v_proj"), kv, h)?;
            }
            set(&mut layer.o, format!("{p}self_attn.o_proj"), h, nh * hd)?;
            if let Some(g) = &mut layer.attn_gate {
                set(g, format!("{p}self_attn.gate_proj"), nh * hd, h)?;
            }
            set(&mut layer.gate, format!("{p}mlp.gate_proj"), inter, h)?;
            set(&mut layer.up, format!("{p}mlp.up_proj"), inter, h)?;
            set(&mut layer.down, format!("{p}mlp.down_proj"), h, inter)?;
        }
        set(&mut self.head, "lm_head".into(), self.cfg.vocab_size, h)?;
        ad.finish()
    }

    /// Bytes of linear weights streamed per decoded token.
    pub fn streamed_bytes(&self) -> usize {
        let mut n = self.head.bytes();
        if let Some(p) = &self.ple {
            n += p.proj.bytes();
        }
        for l in &self.layers {
            n += l.q.bytes() + l.o.bytes() + l.gate.bytes() + l.up.bytes() + l.down.bytes();
            n += l.k.as_ref().map_or(0, |x| x.bytes()) + l.v.as_ref().map_or(0, |x| x.bytes());
            n += l.attn_gate.as_ref().map_or(0, |x| x.bytes());
            if let Some(p) = &l.ple {
                n += p.gate.bytes() + p.proj.bytes();
            }
            if let Some(m) = &l.moe {
                n += m.experts.bytes_per_token();
            }
        }
        n
    }

    /// The weights of each streaming unit (all experts included), in execution order.
    fn unit_lins(&self) -> Vec<Vec<&Lin<'a>>> {
        let mut v: Vec<Vec<&Lin>> = Vec::new();
        if let Some(p) = &self.ple {
            v.push(vec![&p.proj]);
        }
        for l in &self.layers {
            v.push(l.dense_lins());
        }
        v.push(vec![&self.head]);
        v
    }

    /// The streaming units of this model in execution order (see `crate::stream`): the PLE
    /// projection (E2B / E4B), the layers, the LM head. The routed experts of MoE layers are
    /// on-demand parts of their layer.
    pub fn stream_units(&self) -> Vec<crate::stream::UnitSpec> {
        let base = self.ple.is_some() as usize;
        self.unit_lins()
            .into_iter()
            .enumerate()
            .map(|(i, lins)| {
                let layer = i.checked_sub(base).and_then(|l| self.layers.get(l));
                crate::stream::UnitSpec {
                    name: match layer {
                        Some(_) => format!("layer.{}", i - base),
                        None if i == 0 && base == 1 => "ple".into(),
                        None => "lm_head".into(),
                    },
                    ranges: lins.iter().flat_map(|l| l.mem_ranges()).collect(),
                    uses: 1.0,
                    parts: layer.and_then(|l| l.moe.as_ref()).map(|m| m.experts.ranges()).unwrap_or_default(),
                }
            })
            .collect()
    }

    /// Marks the weights of units with `streamed[i]` set as streamed. Accelerator
    /// mappings last for one call (see `Lin::set_transient_device`). A discrete CUDA
    /// plan can retain independent copies of Glimmer weights. Routed experts are read
    /// on demand whatever their layer, so they never keep device state.
    pub fn mark_streamed(&self, streamed: &[bool]) {
        for (lins, &s) in self.unit_lins().iter().zip(streamed) {
            for l in lins {
                l.set_transient_device(s);
            }
        }
        for m in self.layers.iter().filter_map(|l| l.moe.as_ref()) {
            for l in m.experts.lins().into_iter().flatten() {
                l.set_transient_device(true);
            }
        }
    }

    /// Brackets the PLE projection, every layer and the LM head with `hook`'s units (None stops
    /// streaming).
    pub fn set_stream(&mut self, hook: Option<crate::stream::StreamHook>) {
        self.stream = hook;
    }

    /// The unit index of layer `l` (see [`Model::stream_units`]).
    fn layer_unit(&self, l: usize) -> usize {
        l + self.ple.is_some() as usize
    }

    /// Whether the attention caches of new sessions store keys and values as IEEE half
    /// (`kv_cache=f16`) rather than f32: half the memory and half the bytes a decode step reads
    /// per cached position, the scores and outputs computed in f32 from the rounded values. On
    /// the CPU, and with a GPU backend, whose device copies of half caches take the rows as
    /// they are (the default there when the device's copies are half and the model decodes on
    /// the device, [`crate::gpu::session_kv_half`]). Not for bidirectional encoders.
    pub fn set_kv_half(&mut self, on: bool) -> Result<()> {
        self.set_kv_cache(if on { KvFmt::F16 } else { KvFmt::F32 })
    }

    /// [`Self::set_kv_half`] with a format: f32, f16, or q8 (`kv_cache=q8`: int8 head rows with
    /// a half scale per 32 values, `crate::kv_q8`; layers whose head rows are not whole blocks
    /// of 32 keep half rows).
    pub fn set_kv_cache(&mut self, fmt: KvFmt) -> Result<()> {
        if fmt != KvFmt::F32 && self.cfg.bidirectional() {
            bail!("kv_cache={} is not supported for this model", fmt.name());
        }
        self.kv_half = Some(fmt);
        Ok(())
    }

    /// Whether a session made now has half attention caches ([`Self::set_kv_half`]).
    pub fn kv_half(&self) -> bool {
        self.kv_fmt() == KvFmt::F16
    }

    /// How a session made now stores its attention caches ([`Self::set_kv_cache`]).
    pub fn kv_fmt(&self) -> KvFmt {
        self.kv_half.unwrap_or_else(|| {
            if self.cfg.bidirectional() {
                KvFmt::F32
            } else {
                crate::gpu::session_kv_fmt(|| self.device_kv())
            }
        })
    }

    pub fn new_session(&self) -> Session {
        let fmt = self.kv_fmt();
        let caches = self
            .layers
            .iter()
            .map(|l| {
                l.own_kv.then(|| {
                    let mut c = LayerCache::new_fmt(l.n_kv, l.hd, fmt);
                    c.set_limit(self.cfg.max_position_embeddings);
                    c
                })
            })
            .collect();
        Session {
            caches,
            pos: 0,
            gpu: Default::default(),
            iv: Default::default(),
            capture: Vec::new(),
            captured: Vec::new(),
        }
    }

    /// Positions of room a session's caches may hold for [`Self::renew_session`] to keep them
    /// (Gemma 4 26B-A4B: 3.7 GB of keys and values at 8,192).
    pub(crate) const RENEW_ROOM: usize = 8192;

    /// Starts `sess` over: the state [`Self::new_session`] gives, in the session's own caches
    /// where it can be (the caches cut to nothing, their memory and the device's copies kept;
    /// the device syncs from the start at the next pass). The logits after it are a new
    /// session's, bit for bit.
    ///
    /// A new session's caches are memory nothing wrote yet, and the first write to each of its
    /// pages is a page fault: the 0.9 GB of keys and values a pass of 2,048 tokens of Gemma 4
    /// 26B-A4B brings down from an RTX 5080 took 1.1 to 2.0 s to write there, 0.05 s into
    /// memory written before, beside 0.25 s of kernels (docs/gemma-4-26b.md).
    ///
    /// A session whose caches hold room for more than `RENEW_ROOM` (8192) positions and one of
    /// another model are made anew.
    pub fn renew_session(&self, sess: &mut Session) {
        let fmt = self.kv_fmt();
        let fits = sess.caches.len() == self.layers.len()
            && sess.caches.iter().zip(&self.layers).all(|(c, l)| match c {
                Some(c) => l.own_kv && c.same_shape(l.n_kv, l.hd, fmt) && c.room() <= Self::RENEW_ROOM,
                None => !l.own_kv,
            });
        if !fits {
            *sess = self.new_session();
            return;
        }
        // (Every field named: one added later has to be given its new session's value here.)
        let Session {
            caches,
            gpu: _,
            pos,
            iv,
            capture,
            captured,
        } = sess;
        for c in caches.iter_mut().flatten() {
            c.truncate(0);
        }
        *pos = 0;
        *iv = Default::default();
        capture.clear();
        captured.clear();
    }

    /// Ask for all the embedding rows together to avoid faulting them in one at a time.
    fn need_embeddings(&self, tokens: &[u32]) {
        if let Some(s) = &self.stream {
            let h = self.cfg.hidden_size;
            let mut rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| self.embed.row_spans(tk as usize, h)).collect();
            if let Some(ple) = &self.ple {
                let w = self.cfg.num_hidden_layers * self.cfg.hidden_size_per_layer_input;
                rows.extend(tokens.iter().flat_map(|&tk| ple.embed.row_spans(tk as usize, w)));
            }
            s.need_ranges(&rows);
        }
    }

    /// Input rows shared by a prompt and by independent single-token
    /// sessions. Gemma scales the word embeddings and can project one
    /// additional input per layer. Glimmer normalizes the stored rows.
    fn input_rows(&self, tokens: &[u32], mm: &[(usize, &[f32])], x: &mut [f32], width: usize) -> Option<Vec<f32>> {
        let cfg = &self.cfg;
        let (h, nl, t) = (cfg.hidden_size, cfg.num_hidden_layers, tokens.len());
        let eps = cfg.rms_norm_eps as f32;
        let par = t > 1;
        self.need_embeddings(tokens);
        let scale = if cfg.glimmer { 1.0 } else { (h as f32).sqrt() };
        for_chunks(x, h, par, |ti, row| {
            self.embed.row(tokens[ti] as usize, row);
            if scale != 1.0 {
                row.iter_mut().for_each(|v| *v *= scale);
            }
        });
        // Soft tokens replace placeholder embeddings. The per-layer
        // embedding table uses the pad token at those positions.
        for &(i, emb) in mm {
            debug_assert!(i < t && emb.len() == h);
            x[i * h..(i + 1) * h].copy_from_slice(emb);
        }
        self.embed_in(x);
        self.ple.as_ref().map(|ple| {
            let mut tokens = std::borrow::Cow::Borrowed(tokens);
            for &(i, _) in mm {
                tokens.to_mut()[i] = 0;
            }
            let p = cfg.hidden_size_per_layer_input;
            let mut proj = vec![0f32; t * nl * p];
            let unit = crate::stream::enter(&self.stream, 0);
            // Keep the projection on the same kernels as the layers,
            // even when the batch needs more than one decode group.
            for (rows, out) in x.chunks(width * h).zip(proj.chunks_mut(width * nl * p)) {
                linear(&ple.proj, nl * p, h, rows, rows.len() / h, out);
            }
            drop(unit);
            let s_proj = (h as f32).powf(-0.5);
            let s_emb = (p as f32).sqrt();
            let s_out = std::f32::consts::FRAC_1_SQRT_2;
            for_chunks(&mut proj, nl * p, par, |ti, row| {
                let mut emb = vec![0f32; nl * p];
                ple.embed.row(tokens[ti] as usize, &mut emb);
                for l in 0..nl {
                    let chunk = &mut row[l * p..(l + 1) * p];
                    scale_inplace(chunk, s_proj);
                    rmsnorm_f32w_inplace(chunk, &ple.norm, eps);
                    for (j, c) in chunk.iter_mut().enumerate() {
                        *c = (*c + emb[l * p + j] * s_emb) * s_out;
                    }
                }
            });
            proj
        })
    }

    /// The main model's input embedding of `tok`, scaled by sqrt(hidden) (as fed to the drafter).
    pub fn embed_scaled(&self, tok: u32) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let mut e = vec![0f32; h];
        self.embed.row(tok as usize, &mut e);
        // (Muse Glimmer: the row as stored; a pass norms its input rows, see `Self::embed_in`.)
        if !self.cfg.glimmer {
            let scale = (h as f32).sqrt();
            e.iter_mut().for_each(|v| *v *= scale);
        }
        e
    }

    /// Turns rows of [`Self::embed_scaled`] or of multimodal soft tokens (`[t, hidden]`) into
    /// the residual stream entering the first layer: nothing for Gemma, an RMS norm without a
    /// gain for Muse Glimmer.
    pub fn embed_in(&self, rows: &mut [f32]) {
        if self.cfg.glimmer {
            let (h, eps) = (self.cfg.hidden_size, self.cfg.rms_norm_eps as f32);
            let t = rows.len() / h;
            for_chunks(rows, h, t > 1, |_, row| rmsnorm_inplace(row, None, eps));
        }
    }

    /// Logits `[t, vocab]` for final-normed hidden states `[t, hidden]` before the soft cap.
    pub fn logits_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let _unit = crate::stream::enter(&self.stream, self.layer_unit(self.layers.len()));
        self.project_logits(hidden, t)
    }

    /// Caller holds the output unit, possibly across several groups of rows.
    fn project_logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let _timer = prof::start(Cat::Head);
        let _planes = self
            .act_planes
            .map(|p| crate::quant::act_planes_scope_at_least(crate::quant::ActPlanes::all(p.1)));
        let mut logits = crate::kernels::zeros_from(t * cfg.vocab_size, 1 << 16);
        linear(&self.head, cfg.vocab_size, cfg.hidden_size, hidden, t, &mut logits);
        logits
    }

    /// Softcapped logits `[t, vocab]` for final-normed hidden states `[t, hidden]`.
    pub fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let logits = self.logits_raw(hidden, t);
        self.softcap(logits)
    }

    /// [`Self::logits`] on the accelerator's matrix-vector kernels for up to
    /// four rows, including a streamed head the split already holds on the card.
    pub fn logits_device(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let copied = self.stream_copies() && self.gpu_decode_on() && self.head.resident_bytes() != 0;
        if (self.stream.is_none() || copied) && t <= 4 {
            let _timer = prof::start(Cat::Head);
            let (v, h) = (self.cfg.vocab_size, self.cfg.hidden_size);
            let mut logits = vec![0f32; t * v];
            if linear_rows_device(&mut [(&self.head, None, v, &mut logits[..])], h, hidden, t) {
                return self.softcap(logits);
            }
        }
        self.logits(hidden, t)
    }

    fn softcap(&self, mut logits: Vec<f32>) -> Vec<f32> {
        let cfg = &self.cfg;
        let _timer = prof::start(Cat::Head);
        // (Muse Glimmer: the logits times `output_multiplier` first.)
        let mult = cfg.output_multiplier.filter(|_| cfg.glimmer).map_or(1.0, |m| m as f32);
        if let Some(cap) = cfg.final_logit_softcapping {
            let cap = cap as f32;
            for_chunks(&mut logits, 8192, true, |_, c| {
                for v in c.iter_mut() {
                    *v = (*v * mult / cap).tanh() * cap;
                }
            });
        } else if mult != 1.0 {
            for_chunks(&mut logits, 8192, true, |_, c| scale_inplace(c, mult));
        }
        logits
    }

    /// Runs `tokens` through the model starting at `sess.pos`, appending to the KV
    /// cache, and returns the (softcapped) logits for the last token.
    pub fn forward(&self, sess: &mut Session, tokens: &[u32]) -> Vec<f32> {
        let t = tokens.len();
        let h = self.cfg.hidden_size;
        let t0 = crate::clock::Instant::now();
        let measure = t == 1 && self.choosing_device() && self.stream_choice.measuring();
        if t == 1 {
            // OXINFER_GPU_DECODE_CHECK=1: compare every GPU step with the CPU path.
            let before = crate::gpu::decode::check().then(|| sess.clone());
            if let Some((hidden, Some(l))) = self.gpu_step(sess, tokens[0], true) {
                if let Some(mut s2) = before {
                    let hs = self.forward_hidden_cpu(&mut s2, tokens, &[]);
                    crate::gpu::decode::report(s2.pos - 1, &self.logits(&hs, 1), &l);
                }
                if measure {
                    self.stream_choice.record(true, t0.elapsed().as_secs_f64());
                }
                // (A prompt's last token: the head a prompt's pass ends with.)
                return if crate::batch::prompt_head(sess) {
                    self.logits_device(&hidden, 1)
                } else {
                    l
                };
            }
        }
        let hs = if t == 1 {
            self.forward_hidden_cpu(sess, tokens, &[])
        } else {
            self.forward_hidden(sess, tokens)
        };
        let l = if t == 1 && crate::batch::prompt_head(sess) {
            self.logits_device(&hs[(t - 1) * h..], 1)
        } else {
            self.logits(&hs[(t - 1) * h..], 1)
        };
        if measure {
            self.stream_choice.record(false, t0.elapsed().as_secs_f64());
        }
        l
    }

    /// A speculative verification pass (at most 16 tokens): the final-normed hidden states `[t,
    /// hidden]` and the logits `[t, vocab]` of every token, each as a one-token step would give
    /// them (on the GPU, the multi-token decode plan, whose one-token class is plain decoding's
    /// kernels; on the CPU, the batch-invariant decode kernels up to
    /// [`crate::kernels::decode_max_tokens`] tokens).
    pub fn verify_hidden(&self, sess: &mut Session, tokens: &[u32]) -> (Vec<f32>, Vec<f32>) {
        if let Some(r) = self.gpu_verify_hidden(sess, tokens, &[], &mut Vec::new(), false) {
            return r;
        }
        let hs = self.forward_hidden_cpu(sess, tokens, &[]);
        let logits = self.logits(&hs, tokens.len());
        (hs, logits)
    }

    /// Runs `tokens` through the decoder and returns the final-normed hidden states `[t, hidden]`.
    pub fn forward_hidden(&self, sess: &mut Session, tokens: &[u32]) -> Vec<f32> {
        self.forward_hidden_mm(sess, tokens, &[])
    }

    /// A prompt through the GPU prefill plan with the residual after each layer of `cap`
    /// (sorted) copied out: the final-normed hidden states `[t, hidden]` and the captured rows
    /// `[t, cap.len(), hidden]`. None (nothing changed) when the plan cannot run.
    pub fn forward_captures_gpu(&self, sess: &mut Session, tokens: &[u32], cap: &[usize]) -> Option<(Vec<f32>, Vec<f32>)> {
        let mut rows = Vec::new();
        let hs = self.gpu_prefill(sess, tokens, cap, &mut rows)?;
        Some((hs, rows))
    }

    /// Like `forward_hidden`, but positions listed in `mm` (relative to this call, sorted) take
    /// the given embedding (a multimodal soft token in text space) instead of the token
    /// embedding; their per-layer-embedding lookup uses the pad token, as in the reference.
    pub fn forward_hidden_mm(&self, sess: &mut Session, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        if tokens.len() == 1
            && mm.is_empty()
            && let Some((hs, _)) = self.gpu_step(sess, tokens[0], false)
        {
            return hs;
        }
        if mm.is_empty()
            && crate::qwen::prefill_gpu(tokens.len(), "plan")
            && let Some(hs) = self.gpu_prefill(sess, tokens, &[], &mut Vec::new())
        {
            return hs;
        }
        if mm.is_empty()
            && tokens.len() > 1
            && let Some(hs) = self.gpu_prompt_rows(sess, tokens)
        {
            return hs;
        }
        self.forward_hidden_cpu(sess, tokens, mm)
    }

    /// [`crate::generate::TextLm::prefill_hidden`]: a prompt chunk of which only the last
    /// token's hidden state is read (`last`), or none. With KV-sharing layers (Gemma 4 E2B /
    /// E4B), which add nothing to the caches, the GPU prefill runs the layers before them on the
    /// whole chunk and those layers only on its last token (on none for earlier chunks), as
    /// llama.cpp does; the result is then the last token's hidden state alone.
    ///
    /// A chunk of fewer tokens than `crate::qwen::PREFILL_GPU_MIN` (a short next turn, the end
    /// of a prompt the cache held most of) runs on the prefill plan too (`small_prompt_gpu`).
    pub fn prefill_hidden(&self, sess: &mut Session, tokens: &[u32], mm: &[(usize, &[f32])], last: bool) -> Vec<f32> {
        let t = tokens.len();
        if t > 1 && mm.is_empty() && crate::qwen::prefill_gpu(t.max(crate::qwen::PREFILL_GPU_MIN), "plan") {
            if let Some(hs) = self.gpu_prefill_pruned(sess, tokens, last) {
                return hs;
            }
            if t < crate::qwen::PREFILL_GPU_MIN
                && small_prompt_gpu()
                && let Some(hs) = self.gpu_prefill(sess, tokens, &[], &mut Vec::new())
            {
                return hs;
            }
        }
        self.forward_hidden_mm(sess, tokens, mm)
    }

    /// [`metal_quantized_products`] where it applies: a model whose MLPs read quantized
    /// inputs, on a Metal device.
    pub(crate) fn metal_quantized_products(&self) -> Option<QuantizedProducts> {
        (self.layers.first().is_some_and(|l| l.act_scale.is_some()) && crate::gpu::active().is_some_and(|b| b.name() == "metal"))
            .then(metal_quantized_products)
    }

    fn forward_hidden_cpu(&self, sess: &mut Session, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        self.forward_cpu_part(sess, tokens, mm, None, self.cfg.num_hidden_layers)
    }

    /// [`Self::forward_hidden_cpu`] of part of the layers, those of a hybrid pass
    /// (`gpu_hybrid`): with `back` (the first layer and the residual stream entering it,
    /// `[t, hidden]`), from that layer; before `upto` alone, the residual stream after them
    /// (not normed, the session's position unchanged).
    pub(crate) fn forward_cpu_part(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        back: Option<(usize, Vec<f32>)>,
        upto: usize,
    ) -> Vec<f32> {
        let t = tokens.len();
        assert!(t > 0);
        let whole = back.is_none() && upto == self.cfg.num_hidden_layers;
        let _planes = self.act_planes.map(|p| crate::quant::act_planes_scope_at_least(p.0));
        let _gemm = crate::kernels::prompt_gemm_scope(self.prompt_gemm);
        // MLPs that read quantized inputs, on Metal ([`QuantizedProducts`]): float32 products
        // (`gpu::exact`) or none where asked, else the device's half-precision ones.
        let products = self.metal_quantized_products();
        // (A hybrid model's host passes: no product on the device, which would copy a host
        // layer's weights into the room its device layers need.)
        let _cpu = crate::gpu::cpu_scope(products == Some(QuantizedProducts::Cpu) || !whole || self.hybrid.is_split());
        let _exact = crate::gpu::exact_scope(products == Some(QuantizedProducts::Float32));
        if t > 1 && whole {
            let _ = self.gpu_plan();
        }
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let nl = cfg.num_hidden_layers;
        let start = sess.pos;
        let eps = cfg.rms_norm_eps as f32;

        let timer = prof::start(Cat::Embed);
        let (from, mut x, pli) = match back {
            Some((from, x)) => (from, x, None),
            None => {
                let mut x = vec![0f32; t * h];
                let pli = self.input_rows(tokens, mm, &mut x, t);
                (0, x, pli)
            }
        };
        let positions: Vec<usize> = (start..start + t).collect();
        let rope_s = rope_tables(&positions, &self.inv_freq_sliding);
        let rope_f = rope_tables(&positions, &self.inv_freq_full);
        // `vision_bidirectional` (Gemma 3: `image_blocks`): each run of consecutive soft tokens
        // (one image) is a block whose tokens see the whole block; the others stay causal.
        let ext: Option<Vec<usize>> = (cfg.image_blocks().is_some() && !mm.is_empty()).then(|| {
            let mut e: Vec<usize> = (0..t).map(|i| start + i + 1).collect();
            let mut pos: Vec<usize> = mm.iter().map(|m| m.0).collect();
            pos.sort_unstable();
            let mut i = 0;
            while i < pos.len() {
                let mut j = i;
                while j + 1 < pos.len() && pos[j + 1] == pos[j] + 1 {
                    j += 1;
                }
                for &p in &pos[i..=j] {
                    e[p] = start + pos[j] + 1;
                }
                i = j + 1;
            }
            e
        });
        drop(timer);

        // The residual entering layer 0 (after the per-layer inputs were taken from the
        // embeddings, as a pre-hook on layer 0 would see it).
        let iv = sess.iv.active().then(|| sess.iv.clone());
        if let Some(iv) = &iv {
            iv.point(0, &mut x, h, start);
        }
        for (l, layer) in self.layers.iter().enumerate().take(upto).skip(from) {
            let _unit = crate::stream::enter(&self.stream, self.layer_unit(l));
            let rope = if layer.sliding { &rope_s } else { &rope_f };
            self.layer_forward(l, layer, &mut x, t, pli.as_deref(), &mut [sess], rope, ext.as_deref(), iv.as_ref());
            if let Some(iv) = &iv {
                iv.point(2 * l + 2, &mut x, h, start);
            }
            if sess.capture.contains(&l) {
                sess.captured.push((l, x.clone()));
            }
        }

        // Final norm (not after a hybrid pass's host layers).
        if upto < nl {
            return x;
        }
        rmsnorm_f32w_rows_inplace(&mut x, h, &self.final_norm, eps);
        sess.pos += t;
        x
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_forward(
        &self,
        l: usize,
        layer: &Layer,
        x: &mut [f32],
        t: usize,
        pli: Option<&[f32]>,
        sessions: &mut [&mut Session],
        rope: &(Vec<f32>, Vec<f32>),
        ext: Option<&[usize]>,
        iv: Option<&crate::intervene::State>,
    ) {
        use crate::intervene::Target;
        let start = sessions[0].pos;
        let hook = iv.and_then(|s| s.hook(l, start));
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = layer.hd;
        let n_kv = layer.n_kv;
        let eps = cfg.rms_norm_eps as f32;
        let post_eps = cfg.post_eps();
        let half = hd / 2;
        let (cos, sin) = rope;
        let par = t > 1;
        // (A Muse Glimmer GGUF file's query and key rows: rotary pairs side by side.)
        let rot: fn(&mut [f32], &[f32], &[f32]) = if cfg.glimmer_gguf { apply_rope_interleaved } else { apply_rope };

        // ---- Attention ----
        let mut hn = vec![0f32; t * h];
        rmsnorm_f32w_rows(x, h, &layer.ln_in, eps, &mut hn);

        // Q (and K, V when this layer owns its cache) share the input: one fused parallel region.
        let mut q = vec![0f32; t * nh * hd];
        let mut k = vec![0f32; if layer.own_kv { t * n_kv * hd } else { 0 }];
        let mut v = vec![0f32; if layer.own_kv && !layer.k_eq_v { t * n_kv * hd } else { 0 }];
        let mut ag = vec![0f32; if layer.attn_gate.is_some() { t * nh * hd } else { 0 }];
        {
            let mut jobs: Vec<(&Lin, usize, &mut [f32])> = vec![(&layer.q, nh * hd, &mut q[..])];
            if let Some(g) = &layer.attn_gate {
                jobs.push((g, nh * hd, &mut ag[..]));
            }
            if layer.own_kv {
                jobs.push((layer.k.as_ref().unwrap(), n_kv * hd, &mut k[..]));
                if !layer.k_eq_v {
                    jobs.push((layer.v.as_ref().unwrap(), n_kv * hd, &mut v[..]));
                }
            }
            linear_multi(&mut jobs, h, &hn, t);
        }
        let qscale = cfg.query_scale();
        for_chunks(&mut q, hd, par, |i, qh| {
            let ti = i / nh;
            rmsnorm_f32w_inplace(qh, &layer.q_norm, eps);
            rot(qh, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
            if qscale != 1.0 {
                scale_inplace(qh, qscale);
            }
        });

        if layer.own_kv {
            if layer.k_eq_v {
                v = k.clone();
            }
            if cfg.v_norm() {
                for_chunks(&mut v, hd, par, |_, vh| rmsnorm_inplace(vh, None, eps));
            }
            let k_norm = layer.k_norm.as_deref().unwrap();
            for_chunks(&mut k, hd, par, |i, kh| {
                let ti = i / n_kv;
                rmsnorm_f32w_inplace(kh, k_norm, eps);
                rot(kh, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
            });
        }

        let window = if layer.sliding { Some(cfg.sliding_window) } else { None };
        let mut att = vec![0f32; t * nh * hd];
        // Image soft tokens see their whole image on sliding layers (`vision_bidirectional`), on
        // every layer for Gemma 3 (`image_blocks`).
        let ext = if layer.sliding || cfg.image_blocks() == Some(true) {
            ext
        } else {
            None
        };
        // A prompt updates one session. Batched decode shares the
        // projections, but each row sees only its own keys and values.
        if sessions.len() == 1 {
            let sess = &mut sessions[0];
            if layer.own_kv {
                sess.caches[l].as_mut().unwrap().push(&k, &v, t);
            }
            let cache = sess.caches[layer.kv_src].as_ref().expect("kv source cache");
            if !cfg.bidirectional() && t >= PREFILL_ATTN_MIN {
                attention_prefill(&q, cache, nh, t, start, window, ext, &mut att);
            } else {
                attention_ext(&q, cache, nh, t, start, window, !cfg.bidirectional(), ext, &mut att);
            }
        } else {
            assert_eq!(sessions.len(), t);
            let (q_width, kv_width) = (nh * hd, n_kv * hd);
            for (i, sess) in sessions.iter_mut().enumerate() {
                if layer.own_kv {
                    let r = i * kv_width..(i + 1) * kv_width;
                    sess.caches[l].as_mut().unwrap().push(&k[r.clone()], &v[r], 1);
                }
                let cache = sess.caches[layer.kv_src].as_ref().expect("kv source cache");
                let r = i * q_width..(i + 1) * q_width;
                attention_ext(&q[r.clone()], cache, nh, 1, sess.pos, window, true, None, &mut att[r]);
            }
        }

        if layer.attn_gate.is_some() {
            // Muse Glimmer: every attended value times the sigmoid of its gate.
            let ag = &ag[..];
            for_chunks(&mut att, nh * hd, par, |ti, row| {
                for (a, g) in row.iter_mut().zip(&ag[ti * nh * hd..(ti + 1) * nh * hd]) {
                    *a *= 1.0 / (1.0 + (-g).exp());
                }
            });
        }
        let mut o = vec![0f32; t * h];
        linear(&layer.o, h, nh * hd, &att, t, &mut o);
        rmsnorm_f32w_rows_inplace(&mut o, h, &layer.ln_post_attn, post_eps);
        add_inplace(x, &o);
        if let Some(iv) = iv {
            iv.point(2 * l + 1, x, h, start);
        }

        // ---- MLP ----
        rmsnorm_f32w_rows(x, h, &layer.ln_pre_ffn, eps, &mut hn);
        let inter = layer.inter;
        let mut d = o; // reuse buffer [t, h]
        // Decoding on the CPU: projections, activation and quantization in one region.
        // (NVFP4 activations: the MLP reads its inputs as the release's kernels do.)
        if let Some((s, _)) = layer.act_scale {
            crate::glimmer::nvfp4_act(&mut hn, h, s);
        }
        let dense_q = hook.is_none()
            && layer.act_scale.is_none()
            && layer.down.active_lora().is_none()
            && cpu_decode_kernels(&layer.down, h, inter, t);
        let gelu = if cfg.glimmer {
            crate::moe::Act::Silu
        } else {
            crate::moe::Act::GeluTanh
        };
        // A decode step of a mixture-of-experts layer: the router's logits in the same region.
        let mut routes_pre = None;
        let moe_router = layer
            .moe
            .as_ref()
            .filter(|_| dense_q && self.stream.is_none())
            .and_then(|m| Some((m, m.router_input(x, t, h, eps)?)));
        let glu = if let Some((m, xn)) = moe_router {
            let ne = m.experts.n_experts();
            let mut logits = vec![0f32; t * ne];
            let lp = crate::moe::LogitsOut(logits.as_mut_ptr());
            // SAFETY: task `i` writes chunk `i` of `logits` alone.
            let side = |i: usize| unsafe { crate::moe::router_chunk(&m.router, &xn, h, ne, i, lp) };
            let xq = crate::quant::quantize_act_n(&hn, t, h, crate::quant::act_planes(crate::quant::ActUse::Dense));
            let jobs = [(&layer.gate, 0, &layer.up, 0, 0, &layer.down)];
            match linear_glu_batch_q(
                std::slice::from_ref(&xq),
                &jobs,
                inter,
                gelu,
                &mut [],
                Some((t * ne / crate::moe::ROUTER_CHUNK, &side)),
            ) {
                Some(mut xs) => {
                    routes_pre = Some(m.routes(&logits));
                    xs.pop()
                }
                None => linear_glu_q(&layer.gate, &layer.up, inter, h, &hn, t, gelu),
            }
        } else if dense_q {
            linear_glu_q(&layer.gate, &layer.up, inter, h, &hn, t, gelu)
        } else {
            None
        };
        // With routed experts beside the MLP (not streamed), its down projection runs in the
        // experts' first region (`Experts::forward_extra`), below.
        let (fused, mut down_q) = match glu {
            Some(xa) if layer.moe.is_some() && self.stream.is_none() => (true, Some(xa)),
            Some(xa) => {
                linear_batch_q(std::slice::from_ref(&xa), &mut [(&layer.down, 0, &mut d)]);
                (true, None)
            }
            None => (false, None),
        };
        if !fused {
            let mut g = vec![0f32; t * inter];
            let mut u = vec![0f32; t * inter];
            linear_multi(&mut [(&layer.gate, inter, &mut g[..]), (&layer.up, inter, &mut u[..])], h, &hn, t);
            if cfg.glimmer {
                silu_mul(&mut g, &u);
            } else {
                gelu_mul(&mut g, &u);
            }
            if let Some(k) = &hook {
                k.apply(Target::Mlp, &mut g, inter);
            }
            if let Some((_, s)) = layer.act_scale {
                crate::glimmer::nvfp4_act(&mut g, inter, s);
            }
            linear(&layer.down, h, inter, &g, t, &mut d);
        }
        if let Some(m) = &layer.moe {
            // The routed experts, beside the dense MLP, on the same residual.
            let routes = routes_pre.take().unwrap_or_else(|| m.route(x, t, h, eps));
            rmsnorm_f32w_rows(x, h, &m.ln_pre, eps, &mut hn);
            let mut e = vec![0f32; t * h];
            if let Some(xa) = down_q.take() {
                m.experts
                    .forward_extra(&hn, t, h, &routes, &mut e, None, hook.as_ref(), (&layer.down, xa, &mut d));
            } else {
                let unit = self.layer_unit(l);
                let need = |ids: &[usize]| {
                    if let Some(s) = &self.stream {
                        s.need_parts(unit, ids)
                    }
                };
                m.experts.forward(
                    &hn,
                    t,
                    h,
                    &routes,
                    &mut e,
                    self.stream.as_ref().map(|_| &need as &dyn Fn(&[usize])),
                    hook.as_ref(),
                    None,
                );
            }
            rmsnorm_f32w_rows_inplace(&mut d, h, &m.ln_post_dense, eps);
            rmsnorm_f32w_rows_inplace(&mut e, h, &m.ln_post, eps);
            add_inplace(&mut d, &e);
        }
        rmsnorm_f32w_rows_inplace(&mut d, h, &layer.ln_post_ffn, post_eps);
        add_inplace(x, &d);

        // ---- Per-layer embedding injection ----
        if let (Some(pw), Some(pli)) = (&layer.ple, pli) {
            let p = cfg.hidden_size_per_layer_input;
            let nl = cfg.num_hidden_layers;
            let mut gp = vec![0f32; t * p];
            linear(&pw.gate, p, h, x, t, &mut gp);
            for_chunks(&mut gp, p, par, |ti, row| {
                let inp = &pli[(ti * nl + l) * p..(ti * nl + l + 1) * p];
                for (r, &i) in row.iter_mut().zip(inp) {
                    *r = gelu_tanh(*r) * i;
                }
            });
            let mut pr = d;
            linear(&pw.proj, h, p, &gp, t, &mut pr);
            rmsnorm_f32w_rows_inplace(&mut pr, h, &pw.norm, eps);
            add_inplace(x, &pr);
        }

        if layer.layer_scalar != 1.0 {
            let s = layer.layer_scalar;
            for_chunks(x, 4096, par, |_, c| scale_inplace(c, s));
        }
    }
}

/// Whether prompt chunks of fewer than [`crate::qwen::PREFILL_GPU_MIN`] tokens run on the GPU
/// (the prefill plan; one token with captured features on the one-token kernels) instead of the
/// host path, which took 40-130 ms for one Qwen3-8B token and more for a few
/// (`OXINFER_PREFILL_GPU_SMALL=0`: on the host, as before).
pub(crate) fn small_prompt_gpu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_PREFILL_GPU_SMALL").map_or(true, |v| v != "0"))
}

impl Model<'_> {
    /// [`crate::dspark::Target::forward_feats`] on the GPU prefill plan (which copies the
    /// captured rows out); None (nothing changed) when it cannot run there.
    fn gpu_prefill_feats(&self, sess: &mut Session, tokens: &[u32], layers: &[usize], feats: &mut Vec<f32>) -> Option<Vec<f32>> {
        let (t, h) = (tokens.len(), self.cfg.hidden_size);
        let mut cap: Vec<usize> = layers.iter().filter(|&&l| l > 0).map(|&l| l - 1).collect();
        cap.sort_unstable();
        cap.dedup();
        if cap.last().is_some_and(|&l| l >= self.layers.len()) {
            return None;
        }
        let mut rows = Vec::new();
        let hs = self.gpu_prefill(sess, tokens, &cap, &mut rows)?;
        let (nf, nc) = (layers.len(), cap.len());
        feats.clear();
        // (No layers: a pass without the features, `DsparkDecoder::prefill_plain`.)
        if nf == 0 {
            return Some(hs);
        }
        feats.resize(t * nf * h, 0.0);
        crate::kernels::for_chunks(feats, nf * h, true, |ti, f| {
            for (fi, &l) in layers.iter().enumerate() {
                let out = &mut f[fi * h..(fi + 1) * h];
                if l == 0 {
                    out.copy_from_slice(&self.embed_scaled(tokens[ti]));
                    self.embed_in(out);
                } else {
                    let ci = cap.binary_search(&(l - 1)).unwrap();
                    out.copy_from_slice(&rows[(ti * nc + ci) * h..(ti * nc + ci + 1) * h]);
                }
            }
        });
        Some(hs)
    }
}

/// The target of a DSpark draft ([`crate::dspark`]): Gemma 4 (and Gemma 3) text models. The
/// features are read on the CPU path (one-token GPU steps do not record them).
impl crate::dspark::Target for Model<'_> {
    fn device_kv_slot<'s>(&self, sess: &'s mut Session) -> Option<&'s mut crate::gpu::decode::Slot> {
        Some(sess.gpu_slot())
    }
    fn first_logits(&self, hidden: &[f32]) -> Vec<f32> {
        self.logits_device(hidden, 1)
    }
    fn prefill_feats(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        let t = tokens.len();
        if t < crate::qwen::PREFILL_GPU_MIN
            && mm.is_empty()
            && small_prompt_gpu()
            && crate::qwen::prefill_gpu(crate::qwen::PREFILL_GPU_MIN, "plan")
        {
            // One token: the one-token kernels (a verification pass of it); a few: the prefill plan.
            let hs = if t == 1 {
                self.gpu_verify_hidden(sess, tokens, layers, feats, false).map(|r| r.0)
            } else {
                self.gpu_prefill_feats(sess, tokens, layers, feats)
            };
            if let Some(hs) = hs {
                return hs;
            }
        }
        self.forward_feats(sess, tokens, mm, layers, feats)
    }
    fn forward_feats(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        let (t, h) = (tokens.len(), self.cfg.hidden_size);
        // The residual entering layer `l` is layer `l - 1`'s output (the scaled embeddings for 0).
        let mut cap: Vec<usize> = layers.iter().filter(|&&l| l > 0).map(|&l| l - 1).collect();
        cap.sort_unstable();
        cap.dedup();
        // A prompt: on the GPU prefill plan, which copies the captured rows out.
        if mm.is_empty()
            && crate::qwen::prefill_gpu(t, "plan")
            && let Some(hs) = self.gpu_prefill_feats(sess, tokens, layers, feats)
        {
            return hs;
        }
        sess.capture = cap;
        sess.captured.clear();
        let hs = self.forward_hidden_cpu(sess, tokens, mm);
        sess.capture.clear();
        let captured = std::mem::take(&mut sess.captured);
        let nf = layers.len();
        feats.clear();
        feats.resize(t * nf * h, 0.0);
        for (fi, &l) in layers.iter().enumerate() {
            let rows: Vec<f32> = if l == 0 {
                let mut x = vec![0f32; t * h];
                for (ti, row) in x.chunks_mut(h).enumerate() {
                    row.copy_from_slice(&self.embed_scaled(tokens[ti]));
                }
                for &(i, emb) in mm {
                    x[i * h..(i + 1) * h].copy_from_slice(emb);
                }
                self.embed_in(&mut x);
                x
            } else {
                captured
                    .iter()
                    .find(|c| c.0 == l - 1)
                    .map(|c| c.1.clone())
                    .unwrap_or_else(|| panic!("DSpark: target layer {l} out of range"))
            };
            for ti in 0..t {
                feats[(ti * nf + fi) * h..(ti * nf + fi + 1) * h].copy_from_slice(&rows[ti * h..(ti + 1) * h]);
            }
        }
        hs
    }
    fn decode_greedy_feats(
        &self,
        sess: &mut Session,
        first: u32,
        max: usize,
        layers: &[usize],
        feats: &mut Vec<f32>,
        on: &mut dyn FnMut(u32) -> crate::generate::Chain,
    ) -> Option<usize> {
        Model::decode_greedy_feats(self, sess, first, max, layers, feats, on)
    }
    fn forward_verify(&self, sess: &mut Session, tokens: &[u32], layers: &[usize], feats: &mut Vec<f32>, fast: bool) -> Vec<f32> {
        if let Some(l) = self.gpu_verify(sess, tokens, layers, feats, fast) {
            return l;
        }
        let hs = crate::dspark::Target::forward_feats(self, sess, tokens, &[], layers, feats);
        self.logits(&hs, tokens.len())
    }
    fn embed_row(&self, token: u32, out: &mut [f32]) {
        if let Some(s) = &self.stream {
            s.need_ranges(&self.embed.row_ranges(token as usize, self.cfg.hidden_size));
        }
        self.embed.row(token as usize, out);
    }
    fn embed_scale(&self) -> f32 {
        if self.cfg.glimmer {
            1.0
        } else {
            (self.cfg.hidden_size as f32).sqrt()
        }
    }
    fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        self.logits_raw(hidden, t)
    }
    fn lm_head(&self) -> Option<&Lin<'_>> {
        Some(&self.head)
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
    fn truncate(&self, sess: &mut Session, len: usize) {
        sess.truncate(len);
    }
}

/// Snapshots ([`crate::snapshot`]): the position and every layer's own KV cache. Interventions
/// and captures are settings, not state, and are left as they are.
impl crate::snapshot::SessionState for Session {
    fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>) -> Result<()> {
        w.u64s("gemma.pos", &[self.pos as u64])?;
        for (l, c) in self.caches.iter().enumerate() {
            if let Some(c) = c {
                crate::snapshot::write_kv(w, &format!("gemma.kv.{l}"), c)?;
            }
        }
        Ok(())
    }
    fn read_state(&mut self, r: &mut crate::snapshot::SnapReader) -> Result<()> {
        let pos = r.u64s_exact("gemma.pos", 1)?[0] as usize;
        for (l, c) in self.caches.iter_mut().enumerate() {
            if let Some(c) = c {
                crate::snapshot::read_kv(r, &format!("gemma.kv.{l}"), c, pos)?;
            }
        }
        self.pos = pos;
        Ok(())
    }
}

impl crate::intervene::Host for Model<'_> {
    fn n_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }
    fn hidden(&self) -> usize {
        self.cfg.hidden_size
    }
    fn mlp_inter(&self, layer: usize, target: crate::intervene::Target) -> Option<usize> {
        use crate::intervene::Target;
        let l = self.layers.get(layer)?;
        match target {
            Target::Mlp => Some(l.inter),
            Target::Expert(e) => l.moe.as_ref().filter(|m| e < m.experts.n_experts()).map(|m| m.experts.inter),
            Target::Shared => None,
        }
    }
    fn down_column(&self, layer: usize, target: crate::intervene::Target, n: usize) -> Vec<f32> {
        use crate::intervene::Target;
        let l = &self.layers[layer];
        let (down, inter) = match target {
            Target::Expert(e) => {
                let m = l.moe.as_ref().unwrap();
                (&m.experts.down[e], m.experts.inter)
            }
            _ => (&l.down, l.inter),
        };
        let h = self.cfg.hidden_size;
        let mut one = vec![0f32; inter];
        one[n] = 1.0;
        let mut y = vec![0f32; h];
        linear(down, h, inter, &one, 1, &mut y);
        y
    }
    fn component_hooks(&self) -> std::result::Result<(), String> {
        Err(
            "Gemma layers write more than a block's output to the stream between two hook points (per-layer inputs, \
             layer scalars)"
                .into(),
        )
    }
}

impl<'a> Layer<'a> {
    /// The weights every pass reads (all but the routed experts).
    fn dense_lins(&self) -> Vec<&Lin<'a>> {
        let mut v = vec![&self.q, &self.o, &self.gate, &self.up, &self.down];
        v.extend(self.k.iter().chain(self.v.iter()).chain(self.attn_gate.iter()));
        if let Some(p) = &self.ple {
            v.extend([&p.gate, &p.proj]);
        }
        v
    }
}

/// Causal (optionally sliding-window) GQA attention over the cache.
/// `q`: [t, nh, hd] already normed and rotated. `out`: [t, nh, hd].
/// Attention scaling is 1.0 (Gemma 4 relies on QK-norm).
///
/// Work is split per (token, kv head) so the `rep` query heads sharing a KV head read
/// each key/value once. When that gives too few tasks (short decode), it splits per head.
pub(crate) fn attention(q: &[f32], cache: &LayerCache, nh: usize, t: usize, start: usize, window: Option<usize>, out: &mut [f32]) {
    attention_masked(q, cache, nh, t, start, window, true, out)
}

/// `attention` with the causal mask optional: bidirectional (encoders, embedding models) lets every
/// position see the whole cache, or, with a window, the keys less than `window` positions away.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_masked(
    q: &[f32],
    cache: &LayerCache,
    nh: usize,
    t: usize,
    start: usize,
    window: Option<usize>,
    causal: bool,
    out: &mut [f32],
) {
    attention_ext(q, cache, nh, t, start, window, causal, None, out)
}

/// `attention_masked` where query `i` also sees the keys before `ext[i]` (absolute positions; a
/// later bound than causal lets the soft tokens of one image see each other both ways).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_ext(
    q: &[f32],
    cache: &LayerCache,
    nh: usize,
    t: usize,
    start: usize,
    window: Option<usize>,
    causal: bool,
    ext: Option<&[usize]>,
    out: &mut [f32],
) {
    let _timer = prof::start(Cat::Attention);
    match cache.fmt() {
        KvFmt::F16 => attention_kv(q, cache, cache.view_half(), nh, t, start, window, causal, ext, out),
        KvFmt::Q8 => attention_q8(q, cache, nh, t, start, window, causal, ext, out),
        _ => attention_kv(q, cache, cache.view(), nh, t, start, window, causal, ext, out),
    }
}

/// [`attention_ext`] over a q8 cache ([`crate::kv_q8::attend`]): the query heads of a KV head
/// for up to [`crate::kv_q8::PROMPT_TOKENS`] tokens a group, each row's bits its own.
#[allow(clippy::too_many_arguments)]
fn attention_q8(
    q: &[f32],
    cache: &LayerCache,
    nh: usize,
    t: usize,
    start: usize,
    window: Option<usize>,
    causal: bool,
    ext: Option<&[usize]>,
    out: &mut [f32],
) {
    use crate::kv_q8::{Group, QRow};
    let (hd, n_kv) = (cache.hd, cache.n_kv);
    let rep = nh / n_kv;
    let kv = cache.view_q8();
    let mut rows = Vec::with_capacity(t * nh);
    let mut groups = Vec::new();
    // The groups of one KV head together: the threads at work read the same rows.
    for kvh in 0..n_kv {
        for t0 in (0..t).step_by(crate::kv_q8::PROMPT_TOKENS) {
            let r0 = rows.len();
            for ti in t0..(t0 + crate::kv_q8::PROMPT_TOKENS).min(t) {
                let qpos = start + ti;
                let lo = window.map(|w| (qpos + 1).saturating_sub(w)).unwrap_or(0);
                let hi = match (causal, window) {
                    (true, _) => ext.map_or(qpos + 1, |e| e[ti].max(qpos + 1)),
                    (false, Some(w)) => (qpos + w).min(cache.len),
                    (false, None) => cache.len,
                };
                debug_assert!(hi <= cache.len);
                for r in 0..rep {
                    let o = (ti * nh + kvh * rep + r) * hd;
                    rows.push(QRow {
                        q: o,
                        o,
                        lo: lo.min(hi),
                        hi,
                    });
                }
            }
            groups.push(Group {
                kv,
                kvh,
                rows: r0..rows.len(),
            });
        }
    }
    crate::kv_q8::attend(q, &groups, &rows, out);
}

/// [`attention_ext`] over the rows `kv` of `cache` as stored (f32, or half widened as loaded:
/// the same arithmetic on the values the cache holds).
#[allow(clippy::too_many_arguments)]
fn attention_kv<T: crate::kernels::KvElem>(
    q: &[f32],
    cache: &LayerCache,
    kv: KvView<'_, T>,
    nh: usize,
    t: usize,
    start: usize,
    window: Option<usize>,
    causal: bool,
    ext: Option<&[usize]>,
    out: &mut [f32],
) {
    let hd = cache.hd;
    let n_kv = cache.n_kv;
    let rep = nh / n_kv;
    let threads = crate::pool::threads();
    let par = t > 1 || cache.len > 32;
    let lo_of = |ti: usize| window.map(|w| (start + ti + 1).saturating_sub(w)).unwrap_or(0);
    let hi_of = |ti: usize| {
        let qpos = start + ti;
        match (causal, window) {
            (true, _) => ext.map_or(qpos + 1, |e| e[ti].max(qpos + 1)),
            (false, Some(w)) => (qpos + w).min(cache.len),
            (false, None) => cache.len,
        }
    };
    if par && rep > 1 && t * n_kv < threads && hi_of(t - 1) - lo_of(t - 1) > SHARED_MIN_KEYS {
        // Too few (token, KV head) units to keep the threads busy with one task each, over
        // enough keys: the shared-row kernel (same bits) parallelizes over keys and value
        // columns instead of splitting the heads that share a KV row. Shorter ones take a task
        // per head (one parallel region instead of three).
        crate::attn::attend_shared(
            t * n_kv,
            rep,
            hd,
            &|u| hi_of(u / n_kv) - lo_of(u / n_kv),
            &|u, keys, sc| {
                let (ti, kvh) = (u / n_kv, u % n_kv);
                let lo = lo_of(ti);
                let qb = (ti * nh + kvh * rep) * hd;
                let qs: Vec<&[f32]> = (0..rep).map(|r| &q[qb + r * hd..qb + (r + 1) * hd]).collect();
                crate::attn::score_rows(&qs, keys, &|j| kv.k_at(lo + j, kvh), None, sc);
            },
            &|_, _, row| softmax_inplace(row),
            &|u, j| kv.v_at(lo_of(u / n_kv) + j, u % n_kv),
            &|u, r| ((u / n_kv) * nh + (u % n_kv) * rep + r) * hd,
            out,
        );
        return;
    }
    let group = if t * n_kv >= threads { rep } else { 1 };
    // (Half caches too: the NEON kernels widen them as they load.)
    #[cfg(target_arch = "aarch64")]
    if par && group == rep && t >= PREFILL_ATTN_MIN && crate::kernels::attn_neon() && !crate::kernels::attn_unblocked() {
        debug_assert!((0..t).all(|ti| hi_of(ti) <= cache.len));
        return attention_blocked(q, kv, nh, t, &lo_of, &hi_of, out);
    }
    #[cfg(target_arch = "x86_64")]
    if par && group == rep && t >= PREFILL_ATTN_MIN && crate::kernels::simd::avx2() && !crate::kernels::attn_unblocked() {
        debug_assert!((0..t).all(|ti| hi_of(ti) <= cache.len));
        return attention_blocked(q, kv, nh, t, &lo_of, &hi_of, out);
    }
    let groups_per_kv = rep / group;
    let ntasks = t * n_kv * groups_per_kv;
    let op = SendPtr(out.as_mut_ptr());
    let run = |task: usize| {
        let ti = task / (n_kv * groups_per_kv);
        let rem = task % (n_kv * groups_per_kv);
        let kvh = rem / groups_per_kv;
        let h0 = kvh * rep + (rem % groups_per_kv) * group;
        let qpos = start + ti;
        let lo = window.map(|w| (qpos + 1).saturating_sub(w)).unwrap_or(0);
        let hi = match (causal, window) {
            (true, _) => ext.map_or(qpos + 1, |e| e[ti].max(qpos + 1)),
            (false, Some(w)) => (qpos + w).min(cache.len),
            (false, None) => cache.len,
        };
        debug_assert!(hi <= cache.len);
        let n = hi - lo;
        let qbase = (ti * nh + h0) * hd;
        let mut scores = vec![0f32; group * n];
        if n > 0 {
            // Each head against its keys (`dot`'s bits, several keys in flight on x86-64).
            let keys = kv.k_from(lo, kvh);
            for h in 0..group {
                crate::kernels::dots(
                    &q[qbase + h * hd..qbase + (h + 1) * hd],
                    keys,
                    n_kv * hd,
                    &mut scores[h * n..(h + 1) * n],
                );
            }
        }
        for h in 0..group {
            softmax_inplace(&mut scores[h * n..(h + 1) * n]);
        }
        // SAFETY: tasks write disjoint [group*hd] ranges of `out`.
        let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(qbase), group * hd) };
        if n == 0 {
            o.fill(0.0);
        } else {
            // Each head's value rows added in key order (the bits of an `axpy` per key).
            crate::kernels::weighted_values(&scores, kv.v_from(lo, kvh), n_kv * hd, hd, o);
        }
    };
    if par {
        crate::pool::run(ntasks, &run);
    } else {
        for i in 0..ntasks {
            run(i);
        }
    }
}

/// [`attention`] of one new token for each of several independent sequences (a batched decode
/// step): `q` holds a row of `nh` heads per sequence and sequence `i` attends over `caches[i]`
/// up to its last position, into row `i` of `out`. The same kernels and so the same bits as
/// [`attention`] run for each sequence on its own, in one parallel region for all of them
/// instead of a region (or, under [`SHARED_MIN_KEYS`] keys, a serial pass) per sequence.
pub(crate) fn attention_rows(q: &[f32], caches: &[&LayerCache], nh: usize, window: Option<usize>, out: &mut [f32]) {
    let _timer = prof::start(Cat::Attention);
    let b = caches.len();
    if b == 0 {
        return;
    }
    let (hd, n_kv) = (caches[0].hd, caches[0].n_kv);
    let rep = nh / n_kv;
    debug_assert!(caches.iter().all(|c| c.hd == hd && c.n_kv == n_kv && c.len > 0));
    debug_assert!(q.len() == b * nh * hd && out.len() == b * nh * hd);
    if caches.iter().any(|c| c.is_q8()) {
        // (q8 rows: a group per sequence and KV head, every row's bits a one-token step's.)
        let mut rows = Vec::with_capacity(b * nh);
        let mut groups = Vec::with_capacity(b * n_kv);
        let mut rest = Vec::new();
        for (i, c) in caches.iter().enumerate() {
            if !c.is_q8() {
                rest.push(i);
                continue;
            }
            let lo = window.map(|w| c.len.saturating_sub(w)).unwrap_or(0);
            for kvh in 0..n_kv {
                let r0 = rows.len();
                for r in 0..rep {
                    let o = (i * nh + kvh * rep + r) * hd;
                    rows.push(crate::kv_q8::QRow { q: o, o, lo, hi: c.len });
                }
                groups.push(crate::kv_q8::Group {
                    kv: c.view_q8(),
                    kvh,
                    rows: r0..rows.len(),
                });
            }
        }
        crate::kv_q8::attend(q, &groups, &rows, out);
        for i in rest {
            let w = nh * hd;
            attention_rows(&q[i * w..(i + 1) * w], &caches[i..i + 1], nh, window, &mut out[i * w..(i + 1) * w]);
        }
        return;
    }
    // The heads sharing a KV row in one task when there are enough tasks without splitting them.
    let group = if b * n_kv >= crate::pool::threads() { rep } else { 1 };
    let per = n_kv * (rep / group);
    let op = SendPtr(out.as_mut_ptr());
    crate::pool::run(b * per, &|task| {
        let (i, rem) = (task / per, task % per);
        let cache = caches[i];
        let kvh = rem / (rep / group);
        let h0 = kvh * rep + (rem % (rep / group)) * group;
        let qpos = cache.len - 1;
        let lo = window.map(|w| (qpos + 1).saturating_sub(w)).unwrap_or(0);
        let n = qpos + 1 - lo;
        let qbase = (i * nh + h0) * hd;
        // SAFETY: tasks write disjoint [group*hd] ranges of `out`.
        let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(qbase), group * hd) };
        let q = &q[qbase..qbase + group * hd];
        if cache.is_half() {
            attend_row(q, cache.view_half(), lo, n, kvh, o);
        } else {
            attend_row(q, cache.view(), lo, n, kvh, o);
        }
    });
}

/// The query heads `q` (`[group, hd]`) sharing KV head `kvh` against its `n` keys from position
/// `lo` of `kv`, into `o` (`[group, hd]`): a task of [`attention_rows`].
fn attend_row<T: crate::kernels::KvElem>(q: &[f32], kv: KvView<'_, T>, lo: usize, n: usize, kvh: usize, o: &mut [f32]) {
    let (hd, stride) = (kv.hd, kv.n_kv * kv.hd);
    let group = q.len() / hd;
    let mut scores = vec![0f32; group * n];
    let keys = kv.k_from(lo, kvh);
    for h in 0..group {
        crate::kernels::dots(&q[h * hd..(h + 1) * hd], keys, stride, &mut scores[h * n..(h + 1) * n]);
    }
    for h in 0..group {
        softmax_inplace(&mut scores[h * n..(h + 1) * n]);
    }
    crate::kernels::weighted_values(&scores, kv.v_from(lo, kvh), stride, hd, o);
}

/// Fewest keys (a query's last) for which few-token attention with grouped heads takes the
/// shared-row kernel (`attn::attend_shared`, three parallel regions) rather than a task per
/// head (one region, each KV row read by every head that shares it). M5 Max, 8 KV heads of 4
/// query heads, one token: per head 1.4-1.8x faster at 64-1024 keys (6 against 11 us at 64,
/// 22 against 30 at 512), the shared kernel ahead from about 4096.
const SHARED_MIN_KEYS: usize = 1024;

/// Chunks of at least this many tokens take [`attention_prefill`].
pub(crate) const PREFILL_ATTN_MIN: usize = 32;

/// Whether the Qwen-family forward runs a prompt chunk of `t` tokens through
/// [`attention_prefill`] (score and value GEMMs) rather than the per-(token, KV head) loop of
/// [`attention`]. Not on x86-64 with the AVX2 kernels: there the loop scores eight keys at a
/// time and keeps its output sums in registers (`kernels::dots`, `kernels::weighted_values`),
/// and measured 1.1-2.6x faster for the whole prompt than the GEMMs on a 32-core AVX-512 CPU
/// (see docs/performance.md, "x86-64 CPU prefill"). The loop gives a prompt chunk the bits of
/// one-token attention; the GEMMs sum in another order.
pub(crate) fn prefill_attention_gemm(t: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx2() {
        return false;
    }
    // Nor on aarch64 Linux, where the loop has NEON kernels and takes a
    // prompt's queries in blocks over chunks of keys (`attention_blocked`): on a DGX Spark
    // (Cortex-X925 / A725) the GEMMs measured 0.8x of it at 512 tokens (docs/performance.md,
    // "DGX Spark CPU").
    #[cfg(target_arch = "aarch64")]
    if crate::kernels::attn_neon() {
        return false;
    }
    t >= PREFILL_ATTN_MIN
}

/// Queries per task of [`attention_blocked`] (tokens of one KV head's group).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const ATTN_BLOCK_TOKENS: usize = 8;

/// Most query rows (tokens times query heads per KV head) of a block of [`attention_blocked`]
/// that score through key tiles; larger groups keep the per-row scores.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const TILE_ROWS: usize = 64;

/// Whether [`attention_blocked`] scores through key tiles (x86-64 with AVX-512, aarch64 with f32
/// or f16 caches; `OXINFER_ATTN_TILES=0`: per row with `kernels::dots`, to compare; the same
/// bits).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn attn_tiles() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("OXINFER_ATTN_TILES").map_or(true, |v| v != "0"))
}

/// The per-(token, KV head) loop of [`attention_ext`] for a prompt chunk, with the same bits:
/// a task takes the query heads of one KV head for [`ATTN_BLOCK_TOKENS`] tokens and passes the
/// keys, then the values, in chunks that stay in L1 / L2 for all of them, instead of every
/// token streaming all the keys and values it sees from memory (megabytes per layer at a few
/// thousand tokens of context). Each score is the same dot product and each output the same
/// sum in key order.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn attention_blocked<T: crate::kernels::KvElem>(
    q: &[f32],
    cache: KvView<'_, T>,
    nh: usize,
    t: usize,
    lo_of: &(dyn Fn(usize) -> usize + Sync),
    hi_of: &(dyn Fn(usize) -> usize + Sync),
    out: &mut [f32],
) {
    thread_local! {
        // Already const; clippy (1.100) still flags it on Android's thread-local implementation.
        #[allow(clippy::missing_const_for_thread_local)]
        static SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        // A tile of transposed keys.
        #[allow(clippy::missing_const_for_thread_local)]
        static KT: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let (hd, n_kv) = (cache.hd, cache.n_kv);
    let rep = nh / n_kv;
    let stride = n_kv * hd;
    let tb = ATTN_BLOCK_TOKENS;
    // Keys per chunk: about 32 KiB of key (or value) rows.
    let kc = (8192 / hd.max(1)).max(16);
    let nblocks = t.div_ceil(tb);
    let op = SendPtr(out.as_mut_ptr());
    // Each tile of keys (16 with AVX-512, 4 with NEON) transposed once, then scored against every
    // query row of the block that sees one of them (`attn::score_key_tile`, `dot`'s bits).
    let tiles = crate::attn::key_tiles::<T>() && hd.is_multiple_of(8) && rep * tb <= TILE_ROWS && attn_tiles();
    crate::pool::run(nblocks * n_kv, &|task| {
        // The tasks of one KV head together: the threads at work read the same keys and values,
        // which then come from the shared cache rather than each its own from memory.
        let (blk, kvh) = (task % nblocks, task / nblocks);
        let (t0, t1) = (blk * tb, ((blk + 1) * tb).min(t));
        let blo = (t0..t1).map(lo_of).min().unwrap();
        let bhi = (t0..t1).map(hi_of).max().unwrap();
        let width = bhi.saturating_sub(blo);
        SCORES.with(|sc| {
            let mut sc = sc.borrow_mut();
            let need = (t1 - t0) * rep * width;
            if sc.len() < need {
                sc.resize(need, 0.0);
            }
            // Scores: every query of the block against one chunk of keys at a time.
            if tiles {
                use crate::attn::TILE_KEYS;
                KT.with(|kt| {
                    let mut kt = kt.borrow_mut();
                    kt.resize(TILE_KEYS * hd, 0.0);
                    let (mut qs, mut os) = ([std::ptr::null(); TILE_ROWS], [std::ptr::null_mut(); TILE_ROWS]);
                    let scp = sc.as_mut_ptr();
                    let mut j = blo;
                    while j < bhi {
                        let nk = (bhi - j).min(TILE_KEYS);
                        // SAFETY: `key_tiles` holds; the keys `j..j + nk` are in the cache.
                        unsafe { crate::attn::transpose_key_tile(&|k| cache.k_at(j + k, kvh), nk, hd, kt.as_mut_ptr()) };
                        // The rows of the tokens that see a key of the tile (the others' scores
                        // there are never read).
                        let mut n = 0;
                        for ti in (t0..t1).filter(|&ti| lo_of(ti) < j + nk && hi_of(ti) > j) {
                            for h in 0..rep {
                                qs[n] = q[(ti * nh + kvh * rep + h) * hd..].as_ptr();
                                // SAFETY: the row's `nk` scores from `j` are inside its `width`.
                                os[n] = unsafe { scp.add(((ti - t0) * rep + h) * width + j - blo) };
                                n += 1;
                            }
                        }
                        // SAFETY: as above; the query rows are `hd` long.
                        unsafe { crate::attn::score_key_tile(&qs[..n], hd, kt.as_ptr(), nk, &os[..n]) };
                        j += nk;
                    }
                });
            }
            let mut c0 = if tiles { bhi } else { blo };
            while c0 < bhi {
                let c1 = (c0 + kc).min(bhi);
                for ti in t0..t1 {
                    let (j0, j1) = (lo_of(ti).max(c0), hi_of(ti).min(c1));
                    if j0 >= j1 {
                        continue;
                    }
                    let keys = cache.k_from(j0, kvh);
                    for h in 0..rep {
                        let qb = (ti * nh + kvh * rep + h) * hd;
                        let row = ((ti - t0) * rep + h) * width;
                        crate::kernels::dots(&q[qb..qb + hd], keys, stride, &mut sc[row + j0 - blo..row + j1 - blo]);
                    }
                }
                c0 = c1;
            }
            // Every row of the block, the rows side by side (`softmax_inplace`'s bits).
            let scp = sc.as_mut_ptr();
            const SM_ROWS: usize = 32;
            let mut rows = [(std::ptr::null_mut(), 0); SM_ROWS];
            let mut n = 0;
            for ti in t0..t1 {
                let (lo, hi) = (lo_of(ti), hi_of(ti));
                for h in 0..rep {
                    let row = ((ti - t0) * rep + h) * width;
                    // SAFETY: the row's scores `lo..hi` are inside its `width`.
                    rows[n] = (unsafe { scp.add(row + lo - blo) }, hi.max(lo) - lo);
                    n += 1;
                    if n == SM_ROWS {
                        // SAFETY: the rows are disjoint ranges of `sc`.
                        unsafe { crate::kernels::softmax_rows(&rows[..n]) };
                        n = 0;
                    }
                }
            }
            // SAFETY: as above.
            unsafe { crate::kernels::softmax_rows(&rows[..n]) };
            // SAFETY: tasks write disjoint ranges of `out` (the block's tokens, this KV head's
            // query heads).
            let o_of = |ti: usize| unsafe { std::slice::from_raw_parts_mut(op.get().add((ti * nh + kvh * rep) * hd), rep * hd) };
            for ti in t0..t1 {
                o_of(ti).fill(0.0);
            }
            // Values: each chunk of value rows added into every query that sees it, in key order.
            let mut c0 = blo;
            while c0 < bhi {
                let c1 = (c0 + kc).min(bhi);
                for ti in t0..t1 {
                    let (j0, j1) = (lo_of(ti).max(c0), hi_of(ti).min(c1));
                    if j0 >= j1 {
                        continue;
                    }
                    let row = (ti - t0) * rep * width;
                    crate::kernels::weighted_values_add(&sc[row + j0 - blo..], width, j1 - j0, cache.v_from(j0, kvh), stride, hd, o_of(ti));
                }
                c0 = c1;
            }
        });
    });
}

/// Causal (optionally sliding-window, `ext`-extended: see [`attention_ext`]) attention for a
/// prefill chunk as GEMMs: per block of queries and KV head, the scores of the group's query
/// heads against every key one of them sees, masked per row, soft-maxed, times V. A chunk that
/// starts the cache with a plain causal mask goes to the accelerator when there is one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_prefill(
    q: &[f32],
    cache: &LayerCache,
    nh: usize,
    t: usize,
    start: usize,
    window: Option<usize>,
    ext: Option<&[usize]>,
    out: &mut [f32],
) {
    let _timer = prof::start(Cat::Attention);
    let (hd, n_kv) = (cache.hd, cache.n_kv);
    let rep = nh / n_kv;
    let lo_of = |ti: usize| window.map_or(0, |w| (start + ti + 1).saturating_sub(w));
    let hi_of = |ti: usize| ext.map_or(start + ti + 1, |e| e[ti].max(start + ti + 1));
    if ext.is_none()
        && start == 0
        && window.is_none_or(|w| t <= w)
        && let Some(be) = crate::gpu::active()
        && 4.0 * (t * t * nh * hd) as f64 >= 1e8
    {
        // The device's attention scales by 1/sqrt(hd) (Gemma's is 1) and has one KV head per
        // query head.
        let s = (hd as f32).sqrt();
        let qs: Vec<f32> = q.iter().map(|x| x * s).collect();
        let mut k = vec![0f32; t * nh * hd];
        let mut v = vec![0f32; t * nh * hd];
        for (dst, keys) in [(&mut k, true), (&mut v, false)] {
            for_chunks(dst, nh * hd, true, |j, r| {
                for (h, o) in r.chunks_mut(hd).enumerate() {
                    cache.row_into(j, h / rep, keys, o);
                }
            });
        }
        if be.attention(&qs, &k, &v, t, t, nh, hd, true, out) {
            return;
        }
    }
    if !cache.is_f32() {
        // (Half or q8 rows: the loops that read them, `attention_ext`.)
        return attention_ext(q, cache, nh, t, start, window, true, ext, out);
    }
    // aarch64: tiles of queries per KV head on every core's NEON units (the same bits).
    #[cfg(target_arch = "aarch64")]
    if crate::attn_prefill::supported(hd) {
        return crate::attn_prefill::attention(q, cache, nh, t, &lo_of, &hi_of, out);
    }
    attention_prefill_gemm(q, cache, nh, t, lo_of, hi_of, out)
}

/// [`attention_prefill`] on the f32 prefill GEMM: per block of queries and KV head, the scores
/// GEMM, the softmax, then the values GEMM.
fn attention_prefill_gemm(
    q: &[f32],
    cache: &LayerCache,
    nh: usize,
    t: usize,
    lo_of: impl Fn(usize) -> usize + Sync + Copy,
    hi_of: impl Fn(usize) -> usize + Sync + Copy,
    out: &mut [f32],
) {
    let (hd, n_kv) = (cache.hd, cache.n_kv);
    let rep = nh / n_kv;
    let dhp = hd.next_multiple_of(32);
    // Query blocks keep the score matrix to a few tens of MB.
    let max_keys = (0..t).map(hi_of).max().unwrap_or(0) - lo_of(0);
    let tb = ((1usize << 23) / (rep * max_keys.max(1))).clamp(8, 256);
    // Every key a query sees is in `ka..kb`. Each KV head's keys (`[npall][dhp]`) and transposed
    // values (`[hd][npall]`), zero past `kb`, are copied once per call; each block of queries
    // multiplies by a range of them. The buffers are reused from block to block (fresh ones
    // would be zeroed by page faults each time).
    let (ka, kb) = (lo_of(0), (0..t).map(hi_of).max().unwrap_or(0));
    let (nall, npall) = (kb - ka, (kb - ka).next_multiple_of(32));
    let mut kh = vec![0f32; n_kv * npall * dhp];
    for_chunks(&mut kh, dhp, nall * n_kv > 64, |r, row| {
        let (g, j) = (r / npall, r % npall);
        if j < nall {
            row[..hd].copy_from_slice(cache.k_at(ka + j, g));
        }
    });
    let mut vt = vec![0f32; n_kv * hd * npall];
    {
        // Blocks of 64 keys per task, each written into the `hd` rows of its head.
        let kblocks = nall.div_ceil(64);
        let vp = SendPtr(vt.as_mut_ptr());
        crate::pool::run(n_kv * kblocks, &|i| {
            let (g, b) = (i / kblocks, i % kblocks);
            for j in 64 * b..(64 * b + 64).min(nall) {
                for (c, &x) in cache.v_at(ka + j, g).iter().enumerate() {
                    // SAFETY: each task writes its own keys' columns of its head's rows.
                    unsafe { *vp.get().add((g * hd + c) * npall + j) = x }
                }
            }
        });
    }
    let rows_max = (tb * rep).max(8);
    let mut qh = vec![0f32; rows_max * dhp];
    let mut p = vec![0f32; rows_max * npall];
    let mut o = vec![0f32; rows_max * hd];
    let mut b0 = 0;
    while b0 < t {
        let b1 = (b0 + tb).min(t);
        let k0 = lo_of(b0);
        let k1 = (b0..b1).map(hi_of).max().unwrap();
        // Keys `k0..k0 + np` (padded to 32, within the copied ones).
        let np = (k1 - k0).next_multiple_of(32).min(npall - (k0 - ka));
        let rows = (b1 - b0) * rep;
        // At least 8 rows (the GEMM's tile; padding rows are zero).
        let rp = rows.max(8);
        for g in 0..n_kv {
            let qh = &mut qh[..rp * dhp];
            for_chunks(qh, dhp, rows > 64, |r, row| {
                if r < rows {
                    let (ti, h) = (b0 + r / rep, g * rep + r % rep);
                    row[..hd].copy_from_slice(&q[(ti * nh + h) * hd..(ti * nh + h + 1) * hd]);
                } else {
                    row.fill(0.0);
                }
            });
            // Scores `[rp][np]`, then the weights in place (zero outside each row's keys).
            let km = Strided {
                m: &kh[(g * npall + k0 - ka) * dhp..],
                n_out: np,
                n_in: dhp,
                ld: dhp,
            };
            let p = &mut p[..rp * np];
            matmul_quant_multi(&mut [(&km, &mut p[..])], qh, rp);
            for_chunks(p, np, true, |r, row| {
                if r >= rows {
                    row.fill(0.0);
                    return;
                }
                let ti = b0 + r / rep;
                let (lo, hi) = (lo_of(ti) - k0, hi_of(ti) - k0);
                row[..lo].fill(0.0);
                row[hi..].fill(0.0);
                softmax_inplace(&mut row[lo..hi]);
            });
            let vm = Strided {
                m: &vt[g * hd * npall + (k0 - ka)..],
                n_out: hd,
                n_in: np,
                ld: npall,
            };
            let o = &mut o[..rp * hd];
            matmul_quant_multi(&mut [(&vm, &mut o[..])], p, rp);
            let op = SendPtr(out.as_mut_ptr());
            let o = &*o;
            crate::pool::run(rows, &|r| {
                let (ti, h) = (b0 + r / rep, g * rep + r % rep);
                // SAFETY: each row writes its own [hd] slice of `out`.
                let dst = unsafe { std::slice::from_raw_parts_mut(op.get().add((ti * nh + h) * hd), hd) };
                dst.copy_from_slice(&o[r * hd..(r + 1) * hd]);
            });
        }
        b0 = b1;
    }
}

/// A row-major f32 matrix of `n_out` rows of `n_in` values, `ld` apart (a column range of a wider
/// one), as the GEMM's weights.
struct Strided<'a> {
    m: &'a [f32],
    n_out: usize,
    n_in: usize,
    ld: usize,
}

impl QMat for Strided<'_> {
    fn n_out(&self) -> usize {
        self.n_out
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bytes(&self) -> usize {
        self.n_out * self.n_in * 4
    }
    fn dense(&self) -> bool {
        true
    }
    fn dequantize_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        for (r, o) in (r0..r1).zip(out.chunks_mut(self.n_in)) {
            o.copy_from_slice(&self.m[r * self.ld..r * self.ld + self.n_in]);
        }
    }
    unsafe fn rows_t1(&self, _: &crate::quant::QAct, _: usize, _: *mut f32, _: usize, _: usize) {
        unreachable!("f32 matmuls run on the GEMM (dense)")
    }
    unsafe fn rows_tc(&self, _: &crate::quant::QAct, _: usize, _: usize, _: *mut f32, _: usize, _: usize) {
        unreachable!("f32 matmuls run on the GEMM (dense)")
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_mapped_rows_match_word_decoder_and_report_all_spans() {
        use crate::safetensors::MlxQuant;
        let n = 256;
        for (bits, group) in [
            (1, 32),
            (2, 64),
            (3, 32),
            (4, 64),
            (5, 128),
            (6, 64),
            (7, 32),
            (8, 32),
            (4, 1),
            (3, 4),
        ] {
            let stride = n * bits / 8;
            let groups = n / group;
            let codes: Vec<_> = (0..1 + stride * 3).map(|i| (i * 113 + 42) as u8).collect();
            let encode = |seed| {
                let v: Vec<_> = (0..groups * 3)
                    .map(|i| half::bf16::from_f32((i as f32 - seed) * 0.007).to_bits())
                    .collect();
                let bytes: Vec<_> = std::iter::once(0).chain(v.iter().flat_map(|x| x.to_le_bytes())).collect();
                (bytes, v)
            };
            let (s, scales) = encode(4.0);
            let (b, biases) = encode(27.0);
            let q = MlxQuant {
                bits,
                group,
                ..Default::default()
            };
            let table = Table::Mlx {
                parts: [&codes, &s, &b].map(|v| TablePart::Mem(&v[1..])),
                q,
            };
            for r in [2, 0, 1] {
                let ranges = table.row_ranges(r, n);
                for ((ptr, len), (data, bytes)) in ranges.iter().zip([(&codes, stride), (&s, groups * 2), (&b, groups * 2)]) {
                    assert_eq!((*ptr, *len), (data[1 + r * bytes..].as_ptr() as usize, bytes));
                }
                assert_eq!(ranges.len(), 3);
                let w: Vec<_> = codes[1 + r * stride..][..stride]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)
                    .collect();
                let mut expected = vec![0.; n];
                crate::quant::mlx_dequant_row(&w, &scales[r * groups..], &biases[r * groups..], bits, group, &mut expected);
                let mut got = vec![f32::NAN; n];
                table.row(r, &mut got);
                assert_eq!(got, expected);
            }
        }
    }

    /// Both sides of the parallel threshold, with an incomplete final
    /// job. Check every code and scale against the checkpoint's layout.
    #[test]
    fn repacked_fp4_blocks_preserve_codes() {
        for blocks in [1, 37, 65539] {
            for nv in [false, true] {
                let (codes, scales) = if nv { (32, 4) } else { (16, 1) };
                let mut seed = 123456u32;
                let mut bytes = |n| -> Vec<u8> {
                    (0..n)
                        .map(|_| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            (seed >> 24) as u8
                        })
                        .collect()
                };
                // Cold expert entries need not start on word boundaries.
                let p = &bytes(1 + blocks * codes)[1..];
                let s = &bytes(3 + blocks * scales)[3..];
                let mut storage = vec![0xa5; 1 + p.len() + s.len() + 1];
                let out = &mut storage[1..1 + p.len() + s.len()];
                if nv {
                    nvfp4_repack(p, s, out);
                } else {
                    mxfp4_repack(p, s, out);
                }
                let half = codes / scales;
                for (b, o) in out.chunks_exact(codes + scales).enumerate() {
                    for j in 0..scales {
                        let g = b * scales + j;
                        assert_eq!(o[j], s[g] & if nv { 127 } else { 255 });
                        let nib = |k| (p[g * half + k / 2] >> (4 * (k % 2))) & 15;
                        for k in 0..half {
                            assert_eq!(o[scales + j * half + k], nib(k) | nib(k + half) << 4);
                        }
                    }
                }
                assert_eq!(storage[0], 0xa5);
                assert_eq!(*storage.last().unwrap(), 0xa5);
            }
        }
    }

    /// A cache past [`PAR_MOVE_BYTES`] that grows (a prompt past its room) moves its rows over
    /// the thread pool: every row as it was, in each format.
    #[test]
    fn a_large_cache_grows_with_its_rows() {
        for fmt in [KvFmt::F32, KvFmt::F16, KvFmt::Q8] {
            let (n_kv, hd, t) = (4, 64, 40_000);
            let mut c = LayerCache::new_fmt(n_kv, hd, fmt);
            let row = n_kv * hd;
            let k: Vec<f32> = (0..t * row).map(|i| ((i % 977) as f32 - 488.0) / 64.0).collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            c.push(&k, &v, t);
            let before = |c: &LayerCache| match fmt {
                KvFmt::F16 => {
                    let (a, b) = c.data_half();
                    (a.iter().chain(b).map(|x| x.to_bits() as u32).collect::<Vec<_>>(), a.len())
                }
                KvFmt::Q8 => {
                    let (a, b) = c.data_q8();
                    (a.iter().chain(b).map(|&x| x as u32).collect(), a.len())
                }
                _ => {
                    let (a, b) = c.data();
                    (a.iter().chain(b).map(|x| x.to_bits()).collect(), a.len())
                }
            };
            let (rows, n) = before(&c);
            let bytes = n * match fmt {
                KvFmt::F32 => 4,
                KvFmt::F16 => 2,
                _ => 1,
            };
            assert!(bytes >= PAR_MOVE_BYTES, "{fmt:?}: {bytes}");
            let room = c.room();
            c.reserve(4 * room);
            assert!(c.room() > room, "{fmt:?}");
            assert_eq!(before(&c), (rows, n), "{fmt:?}");
        }
    }

    /// A model with routed experts loads with three planes (two for the head) and the routed
    /// models' prompt GEMM; one without with two planes, which its device plans do not
    /// take, and the engine's GEMM.
    #[test]
    fn routed_experts_take_the_planes() {
        let cfg = |moe: bool| -> TextConfig {
            serde_json::from_value(serde_json::json!({
                "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
                "num_attention_heads": 2, "num_key_value_heads": 1, "enable_moe_block": moe,
                "num_experts": 4, "top_k_experts": 2, "moe_intermediate_size": 32,
            }))
            .unwrap()
        };
        if std::env::var_os("OXINFER_GEMMA_ACT_PLANES").is_none() {
            let want = (crate::quant::ActPlanes::all(MOE_DECODE_PLANES), MOE_DECODE_PLANES.min(HEAD_PLANES));
            assert!(default_act_planes(&cfg(true)) == Some(want));
            let dense = (
                crate::quant::ActPlanes::all(DENSE_DECODE_PLANES),
                DENSE_DECODE_PLANES.min(HEAD_PLANES),
            );
            assert!(default_act_planes(&cfg(false)) == Some(dense));
            assert_eq!(device_act_planes(&cfg(false), Some(dense)), 0);
            assert_eq!(device_act_planes(&cfg(true), Some(want)), MOE_DECODE_PLANES);
        }
        assert_eq!(default_prompt_gemm(&cfg(true)), Some(crate::kernels::routed_prompt_gemm()));
        assert_eq!(default_prompt_gemm(&cfg(false)), None);
    }

    /// A dense model's decode steps on int8 matrices (`--quant q8` / `q4`): with the planes
    /// it loads with, two, its steps are those of two planes and nearer the float pass (the
    /// same tokens in one pass on the exact prompt kernels) than with the one plane it had
    /// until December 2026, by its next-token distributions and by its logits. On CellGemma
    /// E4B that plane was 4.9e-3 nats a step and half a nat at one (docs/cellgemma.md);
    /// `examples/planes_check` measures a checkpoint.
    #[test]
    fn a_dense_model_decodes_with_two_planes() {
        let dir = crate::testdir::path("gemma-dense-planes");
        crate::cellgemma::tiny::write_tiny_sharp(&dir, 3).unwrap();
        let files = crate::safetensors::ModelFiles::open(&dir, true).unwrap();
        let ids: Vec<u32> = (0..24u32).map(|i| 3 + (i * 37 + 9) % 197).collect();
        for quant in [Quant::Q8, Quant::Q4] {
            let mut m = Model::load(TextConfig::load(&dir).unwrap(), &files, quant).unwrap();
            let v = m.cfg.vocab_size;
            let float = crate::kernels::exact_prefill_here(|| {
                let hs = m.forward_hidden(&mut m.new_session(), &ids);
                m.logits(&hs, ids.len())
            });
            let steps = |m: &Model| -> Vec<f32> {
                let mut s = m.new_session();
                ids.iter()
                    .flat_map(|&t| {
                        let hs = m.forward_hidden(&mut s, &[t]);
                        m.logits(&hs, 1)
                    })
                    .collect()
            };
            // (The largest divergence of a step from the float pass, and the logits' distance.)
            let far = |x: &[f32]| {
                x.chunks(v).zip(float.chunks(v)).fold((0f64, 0f64), |w, (x, y)| {
                    let d = crate::devcheck::diff("step", 0, x, y);
                    (w.0.max(d.kl), w.1.max(d.logits))
                })
            };
            let default = steps(&m);
            let mut with = |n: usize| {
                m.act_planes = Some((crate::quant::ActPlanes::all(n), n.min(HEAD_PLANES)));
                steps(&m)
            };
            let (one, two) = (with(1), with(2));
            if std::env::var_os("OXINFER_GEMMA_ACT_PLANES").is_none() {
                assert!(default == two, "{quant:?}: the default steps are not two planes'");
            }
            let (f1, f2) = (far(&one), far(&two));
            eprintln!(
                "[tiny dense Gemma {quant:?} on the CPU: decode steps with 1 / 2 planes are {:.1e} / {:.1e} nats from the float pass at most, their logits {:.1e} / {:.1e} of their spread]",
                f1.0, f2.0, f1.1, f2.1
            );
            assert!(
                f2.1 < f1.1 / 10.0,
                "{quant:?}: two planes' logits ({:.1e} of their spread) are not ten times nearer than one's ({:.1e})",
                f2.1,
                f1.1
            );
            assert!(f2.0 <= f1.0 && f2.0 < 1e-5, "{quant:?}: {f2:?} against {f1:?}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The prefill attention (GEMMs over shared key / value copies) against the per-head loop,
    /// for a chunk after earlier positions, with and without a window, and short blocks.
    #[test]
    fn prefill_attention_matches_per_head_loop() {
        crate::pool::init(4);
        let (nh, n_kv, hd) = (8usize, 2usize, 64usize);
        let mut seed = 11u64;
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) % 2001) as f32 / 1000.0 - 1.0
        };
        for (start, t, window) in [(0usize, 40usize, None), (13, 300, None), (5, 97, Some(64)), (200, 33, Some(50))] {
            let mut cache = LayerCache::new(n_kv, hd);
            let n = start + t;
            let k: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
            let v: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
            cache.push(&k, &v, n);
            let q: Vec<f32> = (0..t * nh * hd).map(|_| 0.2 * r()).collect();
            let mut want = vec![0f32; t * nh * hd];
            let mut got = vec![f32::NAN; t * nh * hd];
            attention_ext(&q, &cache, nh, t, start, window, true, None, &mut want);
            attention_prefill(&q, &cache, nh, t, start, window, None, &mut got);
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!((a - b).abs() <= 1e-5, "start {start} t {t} window {window:?} [{i}]: {a} vs {b}");
            }
        }
    }

    /// A prompt chunk's attention (the blocked loop where it runs) gives every token the bits
    /// of its own one-token attention: f32 and half caches, grouped and plain heads, windows,
    /// chunks after earlier positions, and image spans that see later keys (`ext`).
    #[test]
    fn prompt_chunk_attention_has_one_token_bits() {
        crate::pool::init(4);
        let mut seed = 41u64;
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) % 2001) as f32 / 1000.0 - 1.0
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (nh, n_kv, hd, start, t, window, ext, half) in [
            (8usize, 2usize, 64usize, 0usize, 40usize, None, false, false),
            (8, 2, 128, 13, 300, None, false, true),
            (4, 4, 128, 5, 97, Some(64usize), false, false),
            (6, 2, 72, 200, 33, Some(50), false, true),
            (16, 2, 256, 3, 70, None, true, false),
            (4, 1, 20, 0, 129, Some(17), true, true),
        ] {
            let mut cache = LayerCache::new_with(n_kv, hd, half);
            let n = start + t;
            let k: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
            let v: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
            cache.push(&k, &v, n);
            let q: Vec<f32> = (0..t * nh * hd).map(|_| 0.3 * r()).collect();
            // Tokens 10..30 an image that sees itself whole.
            let e: Vec<usize> = (0..t).map(|i| if (10..30).contains(&i) { start + 30 } else { 0 }).collect();
            let ext = ext.then_some(&e[..]);
            let w = nh * hd;
            let mut got = vec![f32::NAN; t * w];
            attention_ext(&q, &cache, nh, t, start, window, true, ext, &mut got);
            for ti in 0..t {
                let mut want = vec![f32::NAN; w];
                let e1 = ext.map(|e| &e[ti..ti + 1]);
                attention_ext(&q[ti * w..(ti + 1) * w], &cache, nh, 1, start + ti, window, true, e1, &mut want);
                assert_eq!(
                    bits(&got[ti * w..(ti + 1) * w]),
                    bits(&want),
                    "{nh} heads on {n_kv} of {hd}, token {ti} of {t} after {start}, window {window:?}, half {half}"
                );
            }
        }
    }

    /// `cargo test --release --lib model::tests::prompt_attention_bench -- --ignored --nocapture`
    /// (ATTN_START, ATTN_T, ATTN_KV, ATTN_REP, ATTN_HD, ATTN_HALF=1, ATTN_THREADS): a prompt
    /// chunk's attention after `ATTN_START` positions, the median of 15 runs (`OXINFER_ATTN_UNBLOCKED=1`
    /// for the loop of a task per token and KV head).
    #[test]
    #[ignore]
    fn prompt_attention_bench() {
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (start, t, n_kv, rep, hd) = (
            env("ATTN_START", 4096),
            env("ATTN_T", 256),
            env("ATTN_KV", 8),
            env("ATTN_REP", 4),
            env("ATTN_HD", 128),
        );
        crate::pool::init(env("ATTN_THREADS", 8));
        let nh = n_kv * rep;
        let n = start + t;
        let mut cache = LayerCache::new_with(n_kv, hd, env("ATTN_HALF", 0) == 1);
        let k: Vec<f32> = (0..n * n_kv * hd).map(|i| ((i * 7919) % 1000) as f32 * 1e-3 - 0.5).collect();
        let v: Vec<f32> = (0..n * n_kv * hd).map(|i| ((i * 104729) % 1000) as f32 * 1e-3 - 0.5).collect();
        cache.push(&k, &v, n);
        let q: Vec<f32> = (0..t * nh * hd).map(|i| ((i * 31) % 100) as f32 * 1e-3 - 0.05).collect();
        let mut out = vec![0f32; t * nh * hd];
        let mut ts = Vec::new();
        for _ in 0..15 {
            let t0 = std::time::Instant::now();
            attention_ext(&q, &cache, nh, t, start, None, true, None, &mut out);
            ts.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ts.sort_by(f64::total_cmp);
        let flops = 4.0 * (t * nh * hd) as f64 * (start as f64 + t as f64 / 2.0);
        println!(
            "start {start} t {t} kv {n_kv} rep {rep} hd {hd}: median {:.2} ms ({:.0} GFLOP/s), best {:.2}; checksum {}",
            ts[7],
            flops / ts[7] / 1e6,
            ts[0],
            out.iter().map(|x| x.to_bits() as u64).sum::<u64>()
        );
    }

    /// A batched decode step's attention gives each sequence the bits of its own one-token
    /// attention: caches of different lengths (under and over the shared-row kernel's minimum),
    /// few sequences (a task per head) and many (a task per KV head), with and without a window.
    #[test]
    fn attention_rows_match_one_token_attention() {
        crate::pool::init(4);
        let mut seed = 23u64;
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) % 2001) as f32 / 1000.0 - 1.0
        };
        for (nh, n_kv, hd, lens, window) in [
            (8usize, 2usize, 64usize, vec![1usize, 40, 300], None),
            (8, 2, 64, vec![1500, 3, 1025, 77, 1024], None),
            (8, 4, 32, vec![5, 90, 200, 33, 64, 65], Some(64usize)),
            (4, 4, 48, vec![10, 2000], None),
        ] {
            let caches: Vec<LayerCache> = lens
                .iter()
                .map(|&n| {
                    let mut c = LayerCache::new(n_kv, hd);
                    let k: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
                    let v: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
                    c.push(&k, &v, n);
                    c
                })
                .collect();
            let b = caches.len();
            let w = nh * hd;
            let q: Vec<f32> = (0..b * w).map(|_| 0.2 * r()).collect();
            let mut want = vec![f32::NAN; b * w];
            for (i, c) in caches.iter().enumerate() {
                attention(&q[i * w..(i + 1) * w], c, nh, 1, c.len - 1, window, &mut want[i * w..(i + 1) * w]);
            }
            let mut got = vec![f32::NAN; b * w];
            attention_rows(&q, &caches.iter().collect::<Vec<_>>(), nh, window, &mut got);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "{nh} heads on {n_kv}, lengths {lens:?}, window {window:?}");
        }
    }

    /// A half cache gives the bits of an f32 cache that holds the same half-rounded values, on
    /// every path of [`attention_ext`] (a task per head or per KV head, the shared-row kernel
    /// past [`SHARED_MIN_KEYS`] keys, prompt chunks, windows, head sizes with tails) and of
    /// [`attention_rows`].
    #[test]
    fn half_cache_matches_f32_cache_of_rounded_values() {
        crate::pool::init(4);
        let mut seed = 31u64;
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) % 2001) as f32 / 1000.0 - 1.0
        };
        let round = |v: &[f32]| v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect::<Vec<f32>>();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (nh, n_kv, hd, start, t, window) in [
            (8usize, 2usize, 64usize, 0usize, 1usize, None),
            (8, 2, 64, 1500, 1, None),
            (8, 8, 64, 2000, 1, None),
            (4, 1, 72, 40, 1, Some(16usize)),
            (16, 2, 128, 17, 40, None),
            (6, 2, 20, 300, 9, Some(100)),
            (8, 2, 256, 1100, 3, None),
        ] {
            let n = start + t;
            let k: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
            let v: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
            let mut full = LayerCache::new(n_kv, hd);
            full.push(&round(&k), &round(&v), n);
            let mut half = LayerCache::new_with(n_kv, hd, true);
            // In two pushes, as a prompt then a step.
            let s = start * n_kv * hd;
            half.push(&k[..s], &v[..s], start);
            half.push(&k[s..], &v[s..], t);
            assert!(half.is_half() && half.len == n);
            let q: Vec<f32> = (0..t * nh * hd).map(|_| 0.2 * r()).collect();
            let (mut want, mut got) = (vec![f32::NAN; q.len()], vec![f32::NAN; q.len()]);
            attention(&q, &full, nh, t, start, window, &mut want);
            attention(&q, &half, nh, t, start, window, &mut got);
            assert_eq!(
                bits(&got),
                bits(&want),
                "{nh} heads on {n_kv} of {hd}, {t} after {start}, window {window:?}"
            );
            if t == 1 {
                let mut got = vec![f32::NAN; q.len()];
                attention_rows(&q, &[&half], nh, window, &mut got);
                assert_eq!(bits(&got), bits(&want), "rows: {nh} heads on {n_kv} of {hd}, {start} keys");
            }
            let (fk, fv) = full.data();
            let (hk, hv) = half.rows_f32(0, half.len);
            assert!(bits(fk) == bits(&hk) && bits(fv) == bits(&hv));
            half.truncate(start);
            assert_eq!(half.rows_f32(0, half.len).0.len(), s);
        }
    }

    /// A q8 cache: every token of a prompt chunk or verification pass gets the bits of its own
    /// one-token step, as does every row of batched steps ([`attention_rows`]), on both of the
    /// q8 kernel's schedules (a task per group, the three phases past 1,024 keys); and each has
    /// the bits of the f32 attention over the cache's widened rows.
    #[test]
    fn q8_cache_steps_rows_and_prompts_agree() {
        crate::pool::init(4);
        let mut seed = 77u64;
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) % 2001) as f32 / 1000.0 - 1.0
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (nh, n_kv, hd, start, t, window) in [
            (8usize, 2usize, 64usize, 0usize, 1usize, None),
            (8, 2, 64, 1500, 1, None),
            (8, 8, 128, 2000, 3, None),
            (4, 1, 96, 40, 1, Some(16usize)),
            (16, 2, 128, 17, 40, None),
            (6, 2, 32, 300, 9, Some(100)),
            (8, 2, 256, 1100, 3, None),
            (4, 2, 512, 60, 12, None),
            (32, 8, 128, 1500, 70, None),
            (16, 2, 128, 3000, 1, Some(2500)),
        ] {
            let n = start + t;
            let k: Vec<f32> = (0..n * n_kv * hd).map(|_| 2.0 * r()).collect();
            let v: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
            let mut q8 = LayerCache::new_fmt(n_kv, hd, KvFmt::Q8);
            let s = start * n_kv * hd;
            q8.push(&k[..s], &v[..s], start);
            q8.push(&k[s..], &v[s..], t);
            assert!(q8.is_q8() && q8.len == n);
            let (wk, wv) = q8.rows_f32(0, n);
            let mut wide = LayerCache::new(n_kv, hd);
            wide.push(&wk, &wv, n);
            let q: Vec<f32> = (0..t * nh * hd).map(|_| 0.2 * r()).collect();
            let mut got = vec![f32::NAN; q.len()];
            attention(&q, &q8, nh, t, start, window, &mut got);
            let mut want = vec![f32::NAN; q.len()];
            attention(&q, &wide, nh, t, start, window, &mut want);
            // The f32 attention's bits over the widened rows.
            assert_eq!(bits(&got), bits(&want), "{nh} heads on {n_kv} of {hd}, {t} after {start}");
            let w = nh * hd;
            for ti in 0..t {
                let mut one = vec![f32::NAN; w];
                attention(&q[ti * w..(ti + 1) * w], &q8, nh, 1, start + ti, window, &mut one);
                assert_eq!(
                    bits(&one),
                    bits(&got[ti * w..(ti + 1) * w]),
                    "token {ti}: {nh} heads on {n_kv} of {hd}, {t} after {start}"
                );
            }
            // Batched rows: three sessions (this cache cut at three lengths).
            let mut cs: Vec<LayerCache> = Vec::new();
            for cut in [n, n.div_ceil(2), 1] {
                let mut c = q8.clone();
                c.truncate(cut);
                cs.push(c);
            }
            let qr: Vec<f32> = (0..cs.len() * w).map(|_| 0.2 * r()).collect();
            let mut rows = vec![f32::NAN; qr.len()];
            attention_rows(&qr, &cs.iter().collect::<Vec<_>>(), nh, window, &mut rows);
            for (i, c) in cs.iter().enumerate() {
                let mut one = vec![f32::NAN; w];
                attention(&qr[i * w..(i + 1) * w], c, nh, 1, c.len - 1, window, &mut one);
                assert_eq!(bits(&one), bits(&rows[i * w..(i + 1) * w]), "row {i}: {nh} heads on {n_kv} of {hd}");
            }
        }
    }

    /// The NEON prefill attention gives the GEMMs' bits: head sizes with and without a tail of
    /// 16 columns, grouped and plain heads, windows, chunks after earlier positions, and image
    /// spans that see later keys (`ext`).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_prefill_attention_matches_gemms() {
        crate::pool::init(4);
        let mut seed = 5u64;
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) % 2001) as f32 / 1000.0 - 1.0
        };
        for (nh, n_kv, hd, start, t, window, ext) in [
            (8usize, 2usize, 64usize, 0usize, 40usize, None, false),
            (8, 2, 64, 13, 300, None, false),
            (4, 4, 128, 5, 97, Some(64usize), false),
            (6, 2, 72, 200, 33, Some(50), false),
            (16, 2, 256, 3, 70, None, true),
            (4, 1, 20, 0, 129, Some(17), true),
        ] {
            let mut cache = LayerCache::new(n_kv, hd);
            let n = start + t;
            let k: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
            let v: Vec<f32> = (0..n * n_kv * hd).map(|_| r()).collect();
            cache.push(&k, &v, n);
            let q: Vec<f32> = (0..t * nh * hd).map(|_| 0.3 * r()).collect();
            // Tokens 10..30 an image that sees itself whole.
            let e: Vec<usize> = (0..t).map(|i| if (10..30).contains(&i) { start + 30 } else { 0 }).collect();
            let ext = ext.then_some(&e[..]);
            let lo_of = |ti: usize| window.map_or(0, |w| (start + ti + 1).saturating_sub(w));
            let hi_of = |ti: usize| ext.map_or(start + ti + 1, |e| e[ti].max(start + ti + 1));
            let mut want = vec![f32::NAN; t * nh * hd];
            let mut got = vec![f32::NAN; t * nh * hd];
            attention_prefill_gemm(&q, &cache, nh, t, lo_of, hi_of, &mut want);
            crate::attn_prefill::attention(&q, &cache, nh, t, &lo_of, &hi_of, &mut got);
            // Bit-identical against the SME GEMM. Without SME (M1-M3) the NEON GEMM's edge tiles
            // (head size 20) round differently, to ~1.6e-5 relative.
            let exact = crate::kernels::sme_available();
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                let ok = a.to_bits() == b.to_bits() || (*a == 0.0 && *b == 0.0) || (!exact && (a - b).abs() <= 1e-4 * b.abs().max(1e-2));
                assert!(ok, "hd {hd} start {start} t {t} [{i}]: {a} vs {b}");
            }
        }
    }
}
