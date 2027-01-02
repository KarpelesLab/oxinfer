//! Rows interleaved four at a time for the CPU decode kernels (llama.cpp's `block_q8_0x4` and
//! `block_q4_0x4`, the layouts of its ggml-cpu "repack" buffers with 4-byte pieces): a matrix of
//! a supported kind whose row count is a multiple of four is stored as groups of four rows, and
//! each group as its blocks in order, the four rows' block `b` together: the four f16 scales,
//! then the values' bytes in 4-byte pieces, `[row 0 bytes 0..4, row 1 bytes 0..4, row 2, row 3,
//! row 0 bytes 4..8, ...]` (Q8_0: 136 bytes, Q4_0: 72, whose byte `j` holds values `j` and
//! `j + 16`). One SDOT by element multiplies a 16-byte piece with four activations and leaves
//! each row's sum in its own lane, so the kernel computes four rows with the instructions plain
//! rows take for one or two (`kernels_ggml.rs`, `x4_kern`). Q4_K, Q5_K and Q6_K super-blocks are
//! laid out the same way (see `layout`: scales first, then the values in pieces), as
//! llama.cpp's `block_q4_Kx8` / `block_q6_Kx8` interleave eight rows.
//!
//! The same bytes are moved, so an interleaved matrix takes no more memory than the plain one;
//! the loader interleaves a tensor in place in a checkpoint read into memory
//! ([`crate::safetensors::ModelFiles::ggml_cpu`]). Mapped checkpoints (too big for memory,
//! streamed, `mmap=1`) keep the file's layout.

use super::GgmlType;
use std::sync::atomic::{AtomicU8, Ordering};

/// The explicit setting: 0 none (`OXINFER_REPACK`, else auto), 1 off, 2 on.
static MODE: AtomicU8 = AtomicU8::new(0);

/// Sets whether checkpoints read into memory have their matrices interleaved for the CPU decode
/// kernels (process-wide, applies to models loaded afterwards). None follows
/// `OXINFER_REPACK`, then the automatic choice for each tensor. Explicit true
/// includes Q5_K expert banks.
pub fn set_repack(on: Option<bool>) {
    MODE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

fn requested() -> Option<bool> {
    match MODE.load(Ordering::Relaxed) {
        1 => Some(false),
        2 => Some(true),
        _ => match std::env::var("OXINFER_REPACK").ok()?.trim() {
            "0" | "off" | "false" | "no" => Some(false),
            "1" | "on" | "true" | "yes" => Some(true),
            _ => None,
        },
    }
}

/// Global setting, on by default. Automatic mode also considers the tensor layout.
pub fn repack_setting() -> bool {
    requested().unwrap_or(true)
}

fn supported() -> bool {
    cfg!(target_arch = "aarch64") && crate::gpu::active().is_none()
}

/// Whether CPU repacking is enabled on this target. GPU kernels read the file layout.
pub fn repack_wanted() -> bool {
    supported() && repack_setting()
}

fn selected(kind: GgmlType, rank: usize, setting: Option<bool>) -> bool {
    // Qwen4 35B Q4_K_M on a DGX Spark: interleaving ~9 GB of Q5_K
    // expert weights added 136 ms at load for <1% change in 16–512 token
    // prompts. Dense Q5_K helped Qwen3.8 27B prompts by 4–11%.
    setting.unwrap_or(kind != GgmlType::Q5_K || rank <= 2)
}

/// Applies the automatic policy to the original tensor, before expert rows are flattened.
pub(crate) fn wanted_for(kind: GgmlType, rank: usize) -> bool {
    supported() && selected(kind, rank, requested())
}

/// Whether a `[n_out, n_in]` matrix of `kind` can be interleaved.
pub fn can_interleave(kind: GgmlType, n_out: usize, n_in: usize) -> bool {
    layout(kind).is_some() && n_out > 0 && n_out.is_multiple_of(4) && n_in.is_multiple_of(kind.block_size())
}

/// How a block of four rows is laid out, in order: the `fields` (offset in the plain block,
/// bytes), each stored for the four rows together, `[row 0 .. row 3]`, or for a `true` field
/// byte by byte, `[row 0 byte 0, row 1 byte 0, .., row 3 byte 0, row 0 byte 1, ..]`; then the
/// `pieces` regions (offset, bytes) in 4-byte pieces, `[row 0 bytes 0..4, row 1 bytes 0..4,
/// row 2, row 3, row 0 bytes 4..8, ..]`. None for the kinds that are not interleaved.
struct Layout {
    fields: &'static [(usize, usize, bool)],
    pieces: &'static [(usize, usize)],
}

const fn layout(kind: GgmlType) -> Option<Layout> {
    Some(match kind {
        GgmlType::Q8_0 => Layout {
            fields: &[(0, 2, false)],
            pieces: &[(2, 32)],
        },
        GgmlType::Q4_0 => Layout {
            fields: &[(0, 2, false)],
            pieces: &[(2, 16)],
        },
        // d, dmin; the twelve bytes of 6-bit scales and mins, the nibbles.
        GgmlType::Q4_K => Layout {
            fields: &[(0, 2, false), (2, 2, false)],
            pieces: &[(4, 12), (16, 128)],
        },
        // Q4_K with a high-bit plane before the nibbles.
        GgmlType::Q5_K => Layout {
            fields: &[(0, 2, false), (2, 2, false)],
            pieces: &[(4, 12), (16, 32), (48, 128)],
        },
        // d, the sixteen int8 scales by sub-block (each sub-block's four together); `ql`, `qh`.
        GgmlType::Q6_K => Layout {
            fields: &[(208, 2, false), (192, 16, true)],
            pieces: &[(0, 128), (128, 64)],
        },
        _ => return None,
    })
}

/// Interleave whole four-byte pieces, from the four source rows in turn.
/// Fixed block lengths keep the bounds checks outside the copy loops.
#[inline(always)]
fn interleave_blocks<const BS: usize>(layout: Layout, src: &[u8], dst: &mut [u8]) {
    let rows = src.as_chunks::<BS>().0;
    let n = rows.len() / 4;
    debug_assert!(src.len() == n * 4 * BS && dst.len() == src.len());
    for (b, out) in dst.chunks_exact_mut(4 * BS).enumerate() {
        let row = [&rows[b], &rows[n + b], &rows[2 * n + b], &rows[3 * n + b]];
        let mut o = 0;
        for &(start, len, by_byte) in layout.fields {
            if by_byte {
                for j in start..start + len {
                    for x in row {
                        out[o] = x[j];
                        o += 1;
                    }
                }
            } else {
                for x in row {
                    out[o..o + len].copy_from_slice(&x[start..start + len]);
                    o += len;
                }
            }
        }
        for &(start, len) in layout.pieces {
            for j in (start..start + len).step_by(4) {
                for x in row {
                    out[o..o + 4].copy_from_slice(&x[j..j + 4]);
                    o += 4;
                }
            }
        }
    }
}

/// One group of four plain rows (`src`, `4 * row_bytes`) interleaved into `dst` (as long).
fn interleave_group(kind: GgmlType, src: &[u8], dst: &mut [u8]) {
    use GgmlType::*;
    match kind {
        Q8_0 => interleave_blocks::<{ Q8_0.type_size() }>(layout(Q8_0).unwrap(), src, dst),
        Q4_0 => interleave_blocks::<{ Q4_0.type_size() }>(layout(Q4_0).unwrap(), src, dst),
        Q4_K => interleave_blocks::<{ Q4_K.type_size() }>(layout(Q4_K).unwrap(), src, dst),
        Q5_K => interleave_blocks::<{ Q5_K.type_size() }>(layout(Q5_K).unwrap(), src, dst),
        Q6_K => interleave_blocks::<{ Q6_K.type_size() }>(layout(Q6_K).unwrap(), src, dst),
        _ => unreachable!("not an interleaved kind"),
    }
}

/// Interleaves `bytes` (a `[n_out, n_in]` matrix of `kind` in the file's layout; see
/// [`can_interleave`]) in place, across the thread pool.
pub fn interleave_in_place(kind: GgmlType, bytes: &mut [u8], n_in: usize) {
    let gb = 4 * kind.row_bytes(n_in);
    assert!(
        bytes.len().is_multiple_of(gb),
        "{kind}: {} bytes are not whole groups of 4 rows",
        bytes.len()
    );
    let groups = bytes.len() / gb;
    // About 256 KiB a task.
    let per = (256 * 1024 / gb).max(1);
    struct Base(*mut u8);
    unsafe impl Sync for Base {}
    impl Base {
        fn get(&self) -> *mut u8 {
            self.0
        }
    }
    let base = Base(bytes.as_mut_ptr());
    crate::pool::run(groups.div_ceil(per), &|t| {
        let mut tmp = vec![0u8; gb];
        for g in t * per..((t + 1) * per).min(groups) {
            // SAFETY: tasks take disjoint groups of `bytes`.
            let grp = unsafe { std::slice::from_raw_parts_mut(base.get().add(g * gb), gb) };
            tmp.copy_from_slice(grp);
            interleave_group(kind, &tmp, grp);
        }
    });
}

/// Block `b` of row `r` in the file's layout (`out`, one block of `kind`), read from the
/// interleaved matrix `data` with rows of `rb` bytes.
#[inline]
pub(super) fn plain_block(kind: GgmlType, data: &[u8], rb: usize, r: usize, b: usize, out: &mut [u8]) {
    let (g, i, ts) = (r / 4, r % 4, kind.type_size());
    let s = &data[g * 4 * rb + 4 * b * ts..g * 4 * rb + 4 * (b + 1) * ts];
    let l = layout(kind).expect("an interleaved kind");
    let mut o = 0;
    for &(src, len, by_byte) in l.fields {
        for j in 0..len {
            out[src + j] = s[o + if by_byte { 4 * j + i } else { len * i + j }];
        }
        o += 4 * len;
    }
    for &(src, len) in l.pieces {
        for j in (0..len).step_by(4) {
            let p = o + 4 * j + 4 * i;
            out[src + j..src + j + 4].copy_from_slice(&s[p..p + 4]);
        }
        o += 4 * len;
    }
}

/// Blocks `b0..b1` of row `r` in the file's layout into `out` (`(b1 - b0)` blocks).
pub(super) fn plain_blocks(kind: GgmlType, data: &[u8], rb: usize, r: usize, b0: usize, b1: usize, out: &mut [u8]) {
    let ts = kind.type_size();
    for (k, b) in (b0..b1).enumerate() {
        plain_block(kind, data, rb, r, b, &mut out[k * ts..(k + 1) * ts]);
    }
}

/// Restore a contiguous range of CPU-interleaved rows to GGUF storage order.
/// One disjoint destination slice per task avoids allocating a buffer per row.
#[cfg(all(feature = "gpu", target_pointer_width = "64", not(target_arch = "wasm32")))]
pub(crate) fn restore_rows(m: &super::GgufMatrix, first: usize, out: &mut [u8]) {
    let rb = m.row_bytes();
    let blocks = m.n_in / m.kind.block_size();
    debug_assert!(m.x4 && out.len().is_multiple_of(rb));
    let rows = (256 * 1024 / rb).max(1).next_multiple_of(4);
    let restore = |start: usize, chunk: &mut [u8]| {
        for (r, dst) in chunk.chunks_exact_mut(rb).enumerate() {
            plain_blocks(m.kind, &m.data, rb, start + r, 0, blocks, dst);
        }
    };
    if let Some(pool) = crate::pool::current()
        && pool.threads() > 1
        && out.len() > rows * rb
    {
        let chunks: Vec<_> = out.chunks_mut(rows * rb).map(std::sync::Mutex::new).collect();
        pool.run(chunks.len(), &|i| restore(first + i * rows, &mut chunks[i].lock().unwrap()));
    } else {
        restore(first, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_repacking_skips_q5_expert_banks() {
        use GgmlType::{Q4_K, Q5_K};
        assert!(!selected(Q5_K, 3, None));
        assert!(selected(Q5_K, 2, None));
        assert!(selected(Q4_K, 3, None));
        assert!(selected(Q5_K, 3, Some(true)));
        assert!(!selected(Q5_K, 2, Some(false)));
    }

    /// A tensor can start at any byte after a GGUF header. Include the
    /// partial last task of a 256 KiB split and verify the surrounding bytes.
    #[test]
    fn unaligned_groups_across_tasks() {
        let n_in = 7 * 256;
        for kind in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K] {
            let rb = kind.row_bytes(n_in);
            let n_out = 4 * (256 * 1024 / (4 * rb) + 1);
            let mut data: Vec<u8> = (0..n_out * rb + 2).map(|i| (i ^ (i >> 8) ^ (i >> 16)) as u8).collect();
            let original = data.clone();
            interleave_in_place(kind, &mut data[1..=n_out * rb], n_in);
            assert_eq!((data[0], data.last()), (original[0], original.last()));
            let mut row = vec![0u8; rb];
            for r in 0..n_out {
                plain_blocks(kind, &data[1..], rb, r, 0, n_in / kind.block_size(), &mut row);
                assert_eq!(row, original[1 + r * rb..1 + (r + 1) * rb], "{kind} row {r}");
            }
        }
    }

    #[cfg(all(feature = "gpu", target_pointer_width = "64", not(target_arch = "wasm32")))]
    #[test]
    fn parallel_restore_preserves_partial_first_and_last_group() {
        use crate::ggml::{GgufMatrix, random_blocks};
        crate::pool::configure(3);
        let (n, k) = (544, 1536);
        for kind in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K] {
            let bytes = random_blocks(kind, n * k / kind.block_size(), &mut 11);
            let m = GgufMatrix::from_bytes(kind, &bytes, n, k).unwrap().to_interleaved().unwrap();
            let rb = m.row_bytes();
            let mut out = vec![0; (n - 6) * rb];
            restore_rows(&m, 1, &mut out);
            assert_eq!(out, bytes[rb..(n - 5) * rb], "{kind}");
        }
    }

    /// Interleaving moves every byte once, and `plain_blocks` reads every row back.
    #[test]
    fn interleave_round_trip() {
        crate::pool::init(3);
        let (n_out, n_in) = (12usize, 5 * 256);
        for kind in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K] {
            let rb = kind.row_bytes(n_in);
            let mut seed = 5u64;
            let plain = crate::ggml::random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let mut x = plain.clone();
            interleave_in_place(kind, &mut x, n_in);
            assert_ne!(x, plain);
            let mut a = x.clone();
            let mut b = plain.clone();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b);
            let mut row = vec![0u8; rb];
            for r in 0..n_out {
                plain_blocks(kind, &x, rb, r, 0, n_in / kind.block_size(), &mut row);
                assert_eq!(row, plain[r * rb..(r + 1) * rb], "{kind} row {r}");
            }
        }
    }
}
