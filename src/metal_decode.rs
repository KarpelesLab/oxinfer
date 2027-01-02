//! Single-token decode on the GPU: the kernels of `metal_decode.metal` and their encoding.

use super::*;
use std::fmt::Write as _;

pub(crate) const SRC: &str = include_str!("metal_decode.metal");
/// The QSA kernels (Qwen4-Exp sparse attention), after `SRC` (they use its attention body).
const QSA_SRC: &str = include_str!("metal_qsa.metal");

/// (rows per threadgroup, SIMD-groups splitting each row) variants compiled for each format.
pub(crate) const MV_VARIANTS: [(usize, usize); 5] = [(1, 1), (1, 2), (1, 4), (2, 4), (4, 4)];

/// Token capacities of the multi-token matvec kernels (a plan of up to N tokens uses the
/// smallest that holds N).
pub(crate) const MVK_TOKENS: [usize; 2] = [8, 16];

/// Token capacities the exact multi-token matvecs are compiled for (`mvk_<fmt>_<rows>_<ks>_<T>`):
/// a step of t tokens runs the smallest that holds t, so its accumulators are no more than it
/// needs.
pub(crate) const MVK_CLASSES: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 16];

/// The multi-token matvec variant for a format, a row of `n_in` values split over `ks`
/// SIMD-groups and steps of up to `tt` tokens: rows per threadgroup (each lane holds a decoded
/// chunk of every row and an accumulator per row and token, and loads each token's x chunk once
/// for the rows), the kernel's kind ([`MvkKind`]) and the row groups of a threadgroup
/// ([`MvkGeo`]). See [`mvk_table`]; `OXINFER_MVK_ROWS=n` / `OXINFER_MVK_KIND=0..8` /
/// `OXINFER_MVK_G=n` override it.
pub(crate) fn mvk_variant(fmt: MvFmt, n_out: usize, n_in: usize, ks: usize, tt: usize, pair: bool) -> (usize, MvkKind, MvkGeo) {
    mvk_variant_with(fmt, n_out, n_in, ks, tt, pair, mma_ok())
}

/// [`mvk_variant`], with SIMD-group matrix kernels (`mma`: [`mma_chains`] found them
/// exact on this device) or without (the kernels a format's library always holds).
fn mvk_variant_with(fmt: MvFmt, n_out: usize, n_in: usize, ks: usize, tt: usize, pair: bool, mma: bool) -> (usize, MvkKind, MvkGeo) {
    // MLX8: keep verification on the four-token sweeps. The fixed-token
    // kernel diverged from single-token products on the M3 Ultra at
    // five tokens with two SIMD-groups on 512-wide rows. The sweep uses
    // the same accumulation order at every length.
    if fmt == MvFmt::Gguf(GgmlType::MLX8) {
        return (1, MvkKind::Sweeps, MvkGeo::ONE);
    }
    let long = n_in / fmt.chunk() > 32 * ks;
    if mma
        && MvkKind::Mma.ok(fmt)
        && mma_fmt_on(fmt)
        && n_out >= if pair || !mma_few_on() { MVK_FEW_ROWS } else { MVK_M3_ROWS[0] }
        // (Few rows up to 8 tokens: in Muse Glimmer's verification of 9 to 16 rows, beside the
        // fast matmuls of its query projections, its 256-row keys and values on the matrices
        // cost 3 ms a pass, 78-83 -> 81-86.)
        && (n_out >= MVK_FEW_ROWS || tt <= 8)
        && tt >= mma_from(fmt, n_out, n_in, pair)
        && std::env::var_os("OXINFER_MVK_KIND").is_none()
    {
        return (8, MvkKind::Mma, mma_geo(n_out));
    }
    let (nr, kind, g) = if fmt == MvFmt::Gguf(GgmlType::NVFP4) {
        // NVFP4: keep each chunk's codes as half and scales as float (WNvf). Measured
        // on the M3 Ultra with Glimmer's 19968 x 6656 pairs and 6656 x 19968 down:
        // 8 tokens in 1100 / 671 us, formerly 1697 / 999. Four row groups for the
        // pairs at 5-8 tokens (8 tokens in 1319 us on one). Elsewhere keep WGen.
        if pair && tt > 8 {
            (2, MvkKind::Sweeps, 1)
        } else if (2..=4).contains(&tt) && !(pair && tt > 2) && crate::metal::gpu_class() == crate::metal::GpuClass::M3 {
            // The codes packed as stored, made at each use (`WNvfP`), below the SIMD-group
            // matrices' token counts: Muse Glimmer's 19968 x 6656 pairs at 2 tokens 288.7 us
            // (half codes 337.0, the matrices 420.4); at 2 / 3 tokens on two rows, 6656 x
            // 19968 165.0 / (the matrices 212.2), 4096 x 6656 40.8 / 56.5 (55.7 / 67.8 on the
            // matrices), 6656 x 4096 36.9 / 49.6 (47.5 / 54.8), 256 x 6656 8.5 / 10.9 (half
            // codes 9.0 / 11.7; 13.0 / 15.0 at 4).
            (if pair { 1 } else { 2 }, MvkKind::Packed, 1)
        } else if tt >= 2 && crate::metal::gpu_class() == crate::metal::GpuClass::M3 {
            (
                if pair || tt == 2 { 1 } else { 2 },
                MvkKind::Half,
                if pair && tt >= 5 { 4 } else { 1 },
            )
        } else {
            (if pair { 1 } else { 2 }, MvkKind::Float, 1)
        }
    } else if let Some((nr, kind)) = mvk_rows_m3(fmt, n_out, long, ks, tt, pair) {
        // (Its own row counts, few rows included.)
        (nr, kind, 0)
    } else if pair {
        mvk_pair_table(fmt, long, ks, tt)
    } else {
        let (nr, kind) = mvk_table(fmt, long, n_out >= MVK_TALL, ks, tt);
        (nr, kind, 1)
    };
    // Few rows: a threadgroup each, to spread them over the GPU.
    let (nr, g) = match g {
        0 => (nr, 1),
        _ if n_out < MVK_FEW_ROWS => (1, 1),
        _ => (nr, g),
    };
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    static OVER: std::sync::OnceLock<(Option<usize>, Option<usize>, Option<usize>)> = std::sync::OnceLock::new();
    let (r, h, eg) = *OVER.get_or_init(|| {
        (
            env("OXINFER_MVK_ROWS").filter(|r| [1, 2, 4, 8].contains(r)),
            env("OXINFER_MVK_KIND").filter(|&k| k < MvkKind::ALL.len()),
            env("OXINFER_MVK_G"),
        )
    });
    let kind = h.map_or(kind, |k| MvkKind::ALL[k]);
    // (Reduced token by token: rows of up to MVK_MAX_C chunks a lane, up to 8 tokens.)
    let c = mvk_lane_chunks(fmt, n_in, ks);
    let far = c > MVK_MAX_C || tt > 8;
    let kind = match kind {
        _ if !kind.ok(fmt) => MvkKind::Float,
        MvkKind::OneF if far => MvkKind::Float,
        MvkKind::OneH if far => MvkKind::Half,
        MvkKind::OneP if far => MvkKind::Packed,
        k => k,
    };
    let nr = r.unwrap_or(nr);
    let geo = MvkGeo {
        g: eg.unwrap_or(g),
        c: if kind.per_token() { c } else { 1 },
    };
    (nr, kind, if geo.valid(nr, ks, tt, kind) { geo } else { MvkGeo::ONE })
}

/// Whether [`mma_chains`] found the device's f32 SIMD-group multiply-accumulate to be a chain of
/// fused multiply-adds in k order (and its SIMD-group sum an xor butterfly): the exact matrix
/// kernels of BF16, NVFP4, Q8_0, IQ4_XS, Q4_K, Q6_K and oxinfer Q4 ([`MvkKind::Mma`]) are taken only then, on M3-class
/// GPUs (measured there). `OXINFER_MVK_MMA=0`: never (see [`mma_fmt_on`]).
pub(crate) fn mma_ok() -> bool {
    MMA_CHAINS.get() == Some(&true)
        && crate::metal::gpu_class() == crate::metal::GpuClass::M3
        && std::env::var("OXINFER_MVK_MMA").map_or(true, |v| v != "0")
}
static MMA_CHAINS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Whether `OXINFER_MVK_MMA` lets a format take [`MvkKind::Mma`]: unset or `1`, every format
/// that has the kernels; a list of format names (`NVFP4,q4`), those only.
fn mma_fmt_on(fmt: MvFmt) -> bool {
    std::env::var("OXINFER_MVK_MMA").map_or(true, |v| v == "1" || v.split(',').any(|n| n == fmt.name()))
}

/// The token count from which the multi-token matvecs of a format with [`MvkKind::Mma`] of
/// `n_out` rows ([`MVK_FEW_ROWS`] or more) take it (`OXINFER_MVK_MMA_FROM=n`: n for all).
/// Measured with `decode_mvk_bench` on an M3 Ultra, us, the exact kernels before / these:
/// - BF16: four four-term products per chunk. At eight tokens Mistral 5 Nano's
///   3072 x 4096 takes 63 / 46 us, 1536 x 3072 31 / 24, 3072 x 768 18 / 19.
///   At seven tokens 4096 x 4096 takes 69 / 63 us and 12288 x 4096 pairs
///   425 / 320. Keep small projections and shorter steps on vector kernels.
/// - Q8_0: keep the scale outside each block's dot product. At 2 / 3 / 8 tokens a
///   24832 x 2048 matrix took 74 / 112, 147 / 112, 405 / 116 us. Short projections
///   can take longer on the matrices, e.g. 2048 x 512 up to 6 tokens. Gate/up pairs
///   at width 2048 also need more tokens to make up for the larger threadgroups.
/// - IQ4_XS: two four-term products, scaled together. Qwen4-35B-A3B GSQ-RCO
///   at eight tokens: 8192 x 2048 99 / 43 us (two SIMD-groups on the matrices),
///   4096 x 2048 60 / 29, 2048 x 4096 69 / 30. Keep the vector kernels on
///   smaller projections, pairs and steps of up to three tokens.
/// - Q6_K splits each quarter's eight products in half and applies its
///   scale after the dot. 4096 x 12288 at 4 tokens 193 / 157 us, 151936 x 4096
///   at 8 tokens 2947 / 1449. At 4096 x 4096 the crossover is later, 62 / 64
///   at 6 and 75 / 64 at 7 tokens. Keep pairs and small matrices on vectors.
/// - NVFP4: 3 for rows of more than 8192 values, else 4; gate / up pairs 3 (fewer tokens: the
///   packed codes, see [`mvk_variant`]). Muse Glimmer's shapes at 2 / 3 / 8 / 16 tokens, before
///   the packed codes: 6656 x 19968
///   241.8 / 200.1, 296.5 / 204.0, 670.1 / 220.4, 1295.0 / 353.4; 19968 x 6656 pairs 334.9 /
///   385.3, 494.9 / 389.0, 1093.5 / 402.4, 2901.7 / 649.4; 4096 x 6656 53.1 / 55.7, 88.8 /
///   55.7, 165.2 / 57.6, 328.9 / 94.8; 6656 x 4096 51.0 / 47.5, 102.5 / 47.1, 155.8 / 48.8,
///   336.4 / 88.1; the 202048 x 6656 head 2087 / 1718, 2488 / 1733, 6567 / 1791, 13612 /
///   3237. (The 256-row keys and values have too few threadgroups of 8 rows: 22.0 / 52.6 at 8
///   tokens.)
/// - Below [`MVK_FEW_ROWS`] rows (on [`mma_geo`]'s copies of the SIMD-groups): Q4_K and Q4
///   from 8, NVFP4 never. Alone they are faster (256 x 6656 at 4 / 6 tokens against the exact
///   kernels: Q4_K 12.0 / 13.0, 15.9 / 13.9; NVFP4 15.0 / 13.9; Q4 13.4 / 15.0, 19.1 / 14.8;
///   512 x 6656 at 3: Q4_K 16.0 / 12.6, NVFP4 19.9 / 13.1, Q4 23.0 / 14.1), but beside the
///   query projections of a step, as Muse Glimmer's keys and values run, NVFP4's lost (see
///   the code). Pairs only from [`MVK_FEW_ROWS`] rows.
/// - Q4_K: 3 from 2048 rows (at 2 tokens [`mvk_rows_m3`]'s kernels are faster), 4 below (1024
///   x 4096 at 2 / 4: 12.4 / 14.5, 16.7 / 15.5 on two copies); pairs 3. At 2 / 3 / 8 / 16
///   tokens, the
///   exact kernels on Q4_K's dequantized values (`q4_k_dot`): Glimmer's 6656 x 19968 238.2 /
///   202.6, 330.9 / 207.0, 760.1 / 224.0, 1398.9 / 366.3; 19968 x 6656 pairs 276.4 / (402),
///   424.6 / 404.4, (1073.9) / 416.9, (4141.9) / 703.9; 4096 x 6656 76.6 / 60.5, 94.9 / 61.6,
///   183.6 / 64.6; Qwen3-8B's 4096 x 4096 60.9 / 39.1, 40.7 / 39.1, 126.8 / 40.2, 279.3 / 68.6;
///   4096 x 12288 108.6 / 100.8, 145.1 / 103.0, 306.8 / 109.7; 12288 x 4096 pairs 134.2 /
///   (150), 181.9 / 151.8, 438.6 / 154.2; 2048 x 4096 21.5 / 23.1, 27.4 / 24.1, 83.7 / 24.9;
///   1024 x 4096 12.7 / 22.2, 14.4 / 22.5, 20.5 / 23.2 (6 tokens), 24.8 / 23.9.
/// - oxinfer Q4 (with an offset per 256 values, the INT4 folder's): 4, pairs 4 (the packed
///   blocks below, see [`mvk_rows_m3`]). 6656 x 19968
///   349.4 / 255.1, 532.0 / 257.7, 703.3 / 273.3; 19968 x 6656 pairs 382.4 / (476.7), 627.2
///   / 481.0, (1472.6) / 499.5; 4096 x 4096 57.1 / 53.4; 1024 x 4096 32.2 / 32.7, 37.3 / 32.2.
fn mma_from(fmt: MvFmt, n_out: usize, n_in: usize, pair: bool) -> usize {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(n) = *N.get_or_init(|| std::env::var("OXINFER_MVK_MMA_FROM").ok().and_then(|v| v.parse().ok())) {
        return n;
    }
    let nvfp4 = fmt == MvFmt::Gguf(GgmlType::NVFP4);
    match fmt {
        MvFmt::Gguf(GgmlType::Q8_0) => match (n_out, n_in, pair) {
            (..512, _, _) => 7,
            (..MVK_FEW_ROWS, _, _) => 5,
            (_, ..=2048, true) => 8,
            (_, ..=3072, true) => 5,
            (4096.., ..=512 | 2048, false) => 3,
            (_, ..=1024, false) => 7,
            _ => 4,
        },
        MvFmt::Gguf(GgmlType::IQ4_XS) => match (n_out, n_in, pair) {
            (4096.., 2048.., false) | (2048.., 4096.., false) => 4,
            _ => usize::MAX,
        },
        MvFmt::Gguf(GgmlType::Q6_K) => match (n_out, n_in, pair) {
            (2048.., 8192.., false) => 4,
            (32768.., 2048.., false) => 5,
            (2048.., 2048.., false) => 7,
            _ => usize::MAX,
        },
        MvFmt::Bf16 => match (n_out, n_in, pair) {
            (..1024, _, _) | (_, ..1536, _) => usize::MAX,
            (_, _, true) | (..=4096, ..=4096, _) => 7,
            _ => 8,
        },
        MvFmt::Q4 if pair => 4,
        _ if pair => 3,
        // (In a step these run beside the query projections: NVFP4's 256-row keys and values
        // cost Muse Glimmer's 4-row steps 49.4 -> 49.9 ms on the matrix kernels, 8 rows 51.9 ->
        // 52.2; Q4_K's 8 rows 50.4 -> 50.1.)
        _ if n_out < MVK_FEW_ROWS && nvfp4 => usize::MAX,
        _ if n_out < MVK_FEW_ROWS => 8,
        // (At 2 and 3 tokens two packed rows are faster, at 3 but for long rows.)
        _ if nvfp4 => {
            if n_in > 8192 {
                3
            } else {
                4
            }
        }
        MvFmt::Gguf(GgmlType::Q4_K) if n_out < MVK_M3_ROWS[1] => 4,
        MvFmt::Gguf(GgmlType::Q4_K) => 3,
        MvFmt::Q4 => 4,
        _ => 2,
    }
}

/// [`MvkKind::Mma`]'s geometry: the lanes' sums in four batches of 8 (`C` 4 in the shader;
/// fewer registers than 32 or 16 at once: 6656 x 19968 at 8 tokens 261.2 / 231.7 / 220.4 us).
/// For a single NVFP4 or BF16 tile without a split, `mvk_mma` subdivides each batch into two groups
/// of four for the same reduction tree with fewer live sums.
const MVK_MMA_GEO: MvkGeo = MvkGeo { g: 1, c: 4 };
/// [`MvkKind::Mma`] for matrices of fewer rows, whose threadgroups of 8 rows are too few for the
/// GPU: the four batches of lanes on two copies of the SIMD-groups (`MVK_MMA_MID`, below
/// [`MVK_M3_ROWS`]`[2]` rows) or four (`MVK_MMA_FEW`, below [`MVK_FEW_ROWS`]), the same sums.
/// `decode_mvk_bench`, M3 Ultra, us at 2 / 4 / 8 tokens, one copy / two / four: Q4_K 1024 x
/// 4096 26.2 / 14.5 / 14.7, 27.8 / 15.5 / 16.9, 30.5 / 19.1 / 22.3; 2048 x 4096 25.9 / 21.9 /
/// 22.7, 24.9 / 22.9 / 23.2, 26.5 / 22.9 / 25.1; 1024 x 6656 at 8 39.6 / 22.3 / 22.0; NVFP4
/// 1024 x 6656 at 8 42.6 / 23.6 / 22.5. Muse Glimmer's 256-row keys and values on four, at 8
/// tokens against the exact kernels before: Q4_K 20.8 / 14.8, NVFP4 22.2 / 14.9, the INT4
/// folder's 23.1 / 15.5; at 16 37.6 / 18.1, 40.4 / 18.5, 42.2 / 19.8.
const MVK_MMA_MID: MvkGeo = MvkGeo { g: 2, c: 4 };
const MVK_MMA_FEW: MvkGeo = MvkGeo { g: 4, c: 4 };

/// Whether matrices of fewer than [`MVK_FEW_ROWS`] rows take [`MvkKind::Mma`]
/// (`OXINFER_MVK_MMA_FEW=0`: not).
fn mma_few_on() -> bool {
    std::env::var("OXINFER_MVK_MMA_FEW").map_or(true, |v| v != "0")
}

/// [`MvkKind::Mma`]'s geometry for a matrix of `n_out` rows.
fn mma_geo(n_out: usize) -> MvkGeo {
    match n_out {
        _ if n_out < MVK_FEW_ROWS => MVK_MMA_FEW,
        _ if n_out < MVK_M3_ROWS[2] => MVK_MMA_MID,
        _ => MVK_MMA_GEO,
    }
}

/// Runs `dec_mma_check` once (the first multi-token plan built on an M3-class GPU, or a test):
/// 4096 random pairs of 8x8 matrices of mixed magnitudes and signs through one
/// multiply-accumulate against the chain of fused multiply-adds, and 4096 SIMD-group sums
/// against an xor butterfly (1, 2, 4, 8, 16) on the host, every result bit for bit (an M3
/// Ultra: all of them). Sets [`mma_ok`]'s answer.
pub(crate) fn mma_chains(be: &MetalBackend) -> bool {
    *MMA_CHAINS.get_or_init(|| {
        if crate::metal::gpu_class() != crate::metal::GpuClass::M3 {
            return false;
        }
        let Some(pipe) = be.named_pipeline("dec_mma_check") else {
            return false;
        };
        let f = Fns::new(be);
        let groups = 4096usize;
        let new_len: MsgNewBufLen = be.o.msg_send();
        let floats = groups * (128 + 128 + 1 + 32);
        let buf = unsafe { new_len(be.device, be.sels.new_buffer_len, floats * 4, 0) };
        if buf.is_null() {
            return false;
        }
        // SAFETY: the buffer holds `floats` floats; no pass reads it yet.
        let a = unsafe { std::slice::from_raw_parts_mut(f.contents(buf) as *mut f32, floats) };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as u32
        };
        for v in a[..groups * 128].iter_mut() {
            let r = rnd();
            let m = 1.0 + (r & 0xffff) as f32 / 65536.0;
            let e = ((r >> 16) % 25) as i32 - 12;
            *v = if r & (1 << 23) != 0 { -m } else { m } * 2f32.powi(e);
        }
        let (ok, _) = run_concurrent(be, &f, std::slice::from_ref(&(0..1)), |e, _| {
            e.pipe(pipe);
            e.buf(buf, 0, 0);
            e.buf(buf, groups * 64 * 4, 1);
            e.buf(buf, groups * 128 * 4, 2);
            e.bytes(&(groups as u32), 3);
            e.dispatch((groups, 1), 32);
        });
        let o = &a[groups * 128..];
        let chains = (0..groups)
            .filter(|&g| (0..64).all(|i| o[g * 128 + i].to_bits() == o[g * 128 + 64 + i].to_bits()))
            .count();
        let sums = (0..groups)
            .filter(|&g| {
                let mut v = [0f32; 32];
                v.copy_from_slice(&o[groups * 129 + 32 * g..groups * 129 + 32 * g + 32]);
                let mut k = 1;
                while k < 32 {
                    for l in (0..32).step_by(2 * k) {
                        v[l] += v[l + k];
                    }
                    k *= 2;
                }
                v[0].to_bits() == o[groups * 128 + g].to_bits()
            })
            .count();
        let same = ok && chains == groups && sums == groups;
        unsafe { (f.void)(buf, f.s_release) };
        if std::env::var_os("OXINFER_METAL_TRACE").is_some() || cfg!(test) {
            eprintln!(
                "[metal: f32 SIMD-group multiply-accumulates {} fused chains ({chains} of {groups}, SIMD-group sums {sums})]",
                if same { "are" } else { "are not" }
            );
        }
        same
    })
}

/// The row counts [`mvk_rows_m3`] tells apart (besides [`MVK_FEW_ROWS`] and [`MVK_TALL`]): the
/// kernels are compiled for one matrix of each ([`format_kernels_src`]).
const MVK_M3_ROWS: [usize; 3] = [256, 2048, 4096];

/// [`mvk_variant`]'s choices on M3-class GPUs for steps of 2 to 8 tokens (the batched rows of
/// concurrent requests) where they differ from [`mvk_table_m3`] / [`mvk_table`] /
/// [`mvk_pair_table`], including matrices of fewer than [`MVK_FEW_ROWS`] rows. Measured with
/// `decode_mvk_bench` over every variant on an M3 Ultra, 2 to 8 tokens, at Qwen3-8B Q4_K_M's
/// shapes (Q4_K 4096 x 4096, 1024 x 4096, 4096 x 12288 and the 12288 x 4096 pair; Q6_K
/// 1024 x 4096, 4096 x 12288 and the 151936 x 4096 head) and Qwen4-35B-A3B's Q8_0 ones
/// (8192 / 4096 / 2048 x 2048, 2048 x 4096, 256 x 8192, 2048 x 512), us before / after:
/// - Q6_K at 2 tokens, one row (float quants reduced token by token for rows of one chunk a
///   lane, half quants for longer ones): 1024 x 4096 31.5 / 12.5, 4096 x 12288 124.5 / 75.0,
///   the head 1166 / 760. Q6_K heads at 6-8 tokens on two half rows: 4640 / 2400 (6),
///   6141 / 2960 (8).
/// - Rows of 1024 to 2047 (grouped-query keys and values), Q4_K and Q6_K: four half rows reduced
///   token by token (Q4_K at 4 tokens 24.7 / 16.4, at 8 32.2 / 24.3; Q6_K 20.9 / 15.7, 40.2 /
///   23.1).
/// - Q4_K gate / up pairs on one row reduced token by token (packed quants from 3 tokens): 4
///   tokens 277 / 233, 8 tokens 515 / 460. Long Q4_K rows at 2 tokens on two packed rows 117 /
///   82.7; Q4_K rows of one chunk a lane: 2048 rows at 2 tokens 34.0 / 23.9, at 4-5 on four
///   packed rows (41.0 / 35.7 at 4); 4096 rows at 2 tokens two packed rows 45.1 / 36.7, at 5
///   81.6 / 70.5.
/// - Q8_0: 256 to 1023 rows of several chunks a lane (256 x 8192) on two half rows from 4
///   tokens (8 tokens 28.3 / 19.3; fewer rows keep one: 4 x 8192 at 8 tokens 12.8, 16.5 on
///   two); rows of 16 chunks on one SIMD-group (2048 x 512, the shared experts' down rows) two
///   rows from 3 tokens (4 tokens 13.8 / 8.5, 8 tokens 20.8 / 13.2); 2048 to 4096 rows of one
///   chunk a lane at 6-8
///   tokens four packed rows reduced token by token (2048 x 4096 at 8: 66.1 / 53.2; 4096 x 2048
///   on two SIMD-groups 57.5 / 49.3). At 2 tokens the first two cost Qwen4-35B-A3B 2% of its
///   2-row steps (`rows_bench`), so they start later.
///
/// Every variant gives the one-token kernel's bits (`decode_mvk_matches_single_token`).
/// `OXINFER_MVK_ROWS_M3=0`: none of these; `=Q8_0,Q6_K` (format names): not those formats'.
fn mvk_rows_m3(fmt: MvFmt, n_out: usize, long: bool, ks: usize, tt: usize, pair: bool) -> Option<(usize, MvkKind)> {
    use GgmlType::*;
    use MvkKind::*;
    if crate::metal::gpu_class() != crate::metal::GpuClass::M3 || !(2..=8).contains(&tt) {
        return None;
    }
    static OFF: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let off = OFF.get_or_init(|| std::env::var("OXINFER_MVK_ROWS_M3").unwrap_or_default());
    if off == "0" || off.contains(fmt.name()) {
        return None;
    }
    let tall = n_out >= MVK_TALL;
    let few = n_out < MVK_FEW_ROWS;
    // (Rows of grouped-query keys and values.)
    let narrow = !few && n_out < MVK_M3_ROWS[1];
    Some(match (fmt, pair) {
        (MvFmt::Gguf(Q4_K), true) if ks == 4 && !long && !few => (1, if tt == 2 { OneH } else { OneP }),
        // (Rows of several chunks a lane: Muse Glimmer's 19968 x 6656 pairs, the quants
        // unpacked through halves: at 2 / 4 / 8 tokens 343 / 678 / 1232 us packed, 267 / 591
        // / 1059 so.)
        (MvFmt::Gguf(Q4_K), true) if ks == 4 && !few => (if tt >= 6 { 2 } else { 1 }, PackedH),
        // (Rows of several chunks a lane at 2 tokens, the LM head's too: two rows, the quants
        // unpacked through halves. On Q4_K's dequantized values (`q4_k_dot`), us: Muse
        // Glimmer's 6656 x 19968 187.3 (two packed rows 238.2, the matrix kernels 205.3), 4096 x
        // 6656 55.3 (76.6, 60.0), 6656 x 4096 43.0 (61.4, 48.5), its 202048 x 6656 head 1541.9
        // (matrix kernels 1800.1); Qwen3-8B's 4096 x 12288 80.3 (108.6, 96.4).)
        (MvFmt::Gguf(Q4_K), false) if ks == 4 && long && tt == 2 && !few && !narrow => (2, PackedH),
        (MvFmt::Gguf(Q4_K), false) if ks == 4 && !tall && !few => match (long, tt) {
            (true, _) => (2, Packed),
            (false, 6..) if n_out >= MVK_M3_ROWS[2] => (2, Packed),
            (false, _) if narrow => (4, OneH),
            // (4096 x 4096 at 2 tokens on the dequantized values: one packed row reduced token
            // by token 30.6 us, two packed rows 60.9.)
            (false, 2) if n_out >= MVK_M3_ROWS[2] => (1, OneP),
            (false, 4 | 5) if n_out >= MVK_M3_ROWS[2] => (2, OneP),
            (false, 2) => (1, OneP),
            (false, 4 | 5) => (4, OneP),
            _ => return None,
        },
        // (oxinfer Q4, the INT4 folder's affine blocks, below the SIMD-group matrices' token
        // counts: the blocks packed as stored, each value made at each use (`WQ4P`). Muse
        // Glimmer's, us at 2 / 3 tokens: 19968 x 6656 pairs 329.8 / 465.6 (half quants 386.1,
        // the matrices 481.0 at 3); 6656 x 19968 186.2 (the matrices 255.1); 4096 x 6656 47.0
        // / 65.3 (77.3 / 76.6); 6656 x 4096 42.5 / 57.6 (65.5 / 63.2).)
        (MvFmt::Q4, true) if ks == 4 && tt <= 3 && !few => (if tt == 2 { 1 } else { 2 }, Packed),
        (MvFmt::Q4, false) if ks == 4 && tt <= 3 && !few => (2, if tt == 3 && !long { OneP } else { Packed }),
        // Qwen4 GSQ-RCO. Keep the unscaled quants as halves. On the M3 Ultra
        // at 8 tokens the 2048 x 4096 projections take 70 us for IQ4_XS on
        // one row and 72 us for Q5_K on four (148 on one float row).
        (MvFmt::Gguf(IQ4_XS | Q5_K), false) if ks == 4 && !long && (MVK_M3_ROWS[1]..MVK_M3_ROWS[2]).contains(&n_out) => match fmt {
            MvFmt::Gguf(IQ4_XS) => (1, OneH),
            _ if tt <= 4 => (1, Half),
            _ => (4, OneH),
        },
        // Two rows in sweeps of four tokens keep the decoded chunks in
        // registers (8192 x 2048 at 8 tokens, 99 us against 109 on one row).
        (MvFmt::Gguf(IQ4_XS), false) if ks == 4 && !long && !tall && n_out >= MVK_M3_ROWS[2] => {
            if tt <= 4 {
                (1, Half)
            } else {
                (2, Sweeps)
            }
        }
        (MvFmt::Gguf(Q5_K), false) if ks == 2 && !long && tall && tt >= 3 => (2, Half),
        (MvFmt::Gguf(Q6_K), false) if ks == 4 && !few => match (long, tt) {
            (false, _) if narrow => (4, OneH),
            (false, 2) => (1, OneF),
            (true, 2) if !tall => (1, Half),
            (false, 4 | 5) if tall => (1, OneH),
            (false, 6..) if tall => (2, Half),
            _ => return None,
        },
        (MvFmt::Gguf(Q8_0), false) => match (ks, long, tt) {
            (4, true, 4..) if few && n_out >= MVK_M3_ROWS[0] => (2, Half),
            (1, false, 3..=4) if !few && !tall => (2, Float),
            (1, false, 5..) if !few && !tall => (2, Half),
            (2 | 4, false, 6..) if (MVK_M3_ROWS[1]..=MVK_M3_ROWS[2]).contains(&n_out) => (4, OneP),
            _ => return None,
        },
        _ => return None,
    })
}

/// Whether to compile every variant of a format's `tt`-token kernels: with `OXINFER_MVK_ALL`
/// (`decode_mvk_bench`), for the formats and token counts of `OXINFER_MVK_FMTS` /
/// `OXINFER_MVK_T` when given.
fn mvk_all_for(f: MvFmt, tt: usize) -> bool {
    if std::env::var_os("OXINFER_MVK_ALL").is_none() {
        return false;
    }
    let fmt_ok = std::env::var("OXINFER_MVK_FMTS").map_or(true, |v| {
        v.split(',')
            .any(|n| n == f.name() || n.strip_suffix('a') == Some(f.name()) || n.strip_suffix("g8") == Some(f.name()))
    });
    let t_ok = std::env::var("OXINFER_MVK_T").map_or(true, |v| {
        v.split(',')
            .filter_map(|t| t.parse::<usize>().ok())
            .any(|t| MVK_CLASSES[mvk_class(t)] == tt)
    });
    fmt_ok && t_ok
}

/// What `OXINFER_MVK_ALL` compiles (and `decode_mvk_bench` measures): rows `OXINFER_MVK_NR`
/// (default 1, 2, 4), kinds `OXINFER_MVK_H` (default all), row groups `OXINFER_MVK_GS` (default
/// 1).
fn mvk_bench_list(k: &str, d: &str) -> Vec<usize> {
    std::env::var(k)
        .unwrap_or(d.into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect()
}

/// How a multi-token matvec's threadgroup is laid out (`MVK_G` in the shader): `g` groups of
/// SIMD-groups for as many sets of rows, each as a threadgroup of the one-group kernel would take
/// them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct MvkGeo {
    pub g: usize,
    /// Chunks a lane of the kinds reduced token by token ([`MvkKind::per_token`]; 1 for the
    /// others): the row length in chunks over the SIMD-groups' lanes, at most [`MVK_MAX_C`].
    pub c: usize,
}

/// Most chunks a lane of the kinds reduced token by token (their decoded quants all kept).
pub(crate) const MVK_MAX_C: usize = 4;

impl MvkGeo {
    pub(crate) const ONE: MvkGeo = MvkGeo { g: 1, c: 1 };
    fn valid(self, nr: usize, ks: usize, tt: usize, kind: MvkKind) -> bool {
        // Threadgroup memory: the reductions' sums (`MVK_RED`).
        let red = 2 * nr * ks * if kind == MvkKind::Sweeps { 1 } else { tt.min(8) } * self.g;
        let c_ok = if kind.per_token() {
            (1..=MVK_MAX_C).contains(&self.c) && tt <= 8
        } else if kind == MvkKind::Mma {
            // (g: the SIMD-groups' copies splitting the lanes' batches, `SP` in the shader.)
            [1, 2, 4].contains(&self.g) && self.g <= self.c.max(1 + (tt > 8) as usize) && [1, 2, 4].contains(&self.c) && nr == 8
        } else {
            self.c == 1
        };
        c_ok && self.g.is_power_of_two() && 32 * ks * self.g <= 1024 && 4 * red <= 16384
    }
    /// The kernel name's suffix.
    fn suffix(self) -> String {
        let mut s = if self.g > 1 { format!("_g{}", self.g) } else { String::new() };
        if self.c > 1 {
            s += &format!("_c{}", self.c);
        }
        s
    }
}

/// Chunks a lane for a row of `n_in` values of `fmt` on `ks` SIMD-groups.
pub(crate) fn mvk_lane_chunks(fmt: MvFmt, n_in: usize, ks: usize) -> usize {
    (n_in / fmt.chunk()).div_ceil(32 * ks).max(1)
}

/// [`mvk_table`] for SiLU / GELU pairs, where each lane holds both matrices' decoded chunks: one
/// row a threadgroup with half quants up to 8 tokens, sweeps of 4 for more (`decode_mvk_bench`
/// with `OXINFER_MVK_PAIR=1`, 12288 x 4096 and 4096 x 4096 pairs: Q8_0 at 8 tokens 851 us with two
/// float rows, 375 with one half; Q4_K 2183 / 540; at 16 tokens Q4_K 1379 in sweeps against
/// 1463-5073).
fn mvk_pair_table(fmt: MvFmt, long: bool, ks: usize, tt: usize) -> (usize, MvkKind, usize) {
    if tt > 8 {
        return (2, MvkKind::Sweeps, 1);
    }
    // Q4_K pairs of rows of one chunk a lane at 6-8 tokens: two packed rows reduced token by
    // token (12288 x 4096 pair, 8 tokens: 622 -> 493 us).
    if !long && ks > 1 && tt >= 6 && fmt == MvFmt::Gguf(GgmlType::Q4_K) {
        return (2, MvkKind::OneP, 1);
    }
    (
        1,
        if matches!(fmt, MvFmt::Bf16 | MvFmt::Gguf(GgmlType::F16)) {
            MvkKind::Float
        } else {
            MvkKind::Half
        },
        // Two row groups a threadgroup at 6-8 tokens (Q8_0 12288 x 4096 pair, 8 tokens: 385 ->
        // 352 us).
        if tt >= 6 && matches!(fmt, MvFmt::Gguf(GgmlType::Q8_0)) {
            2
        } else {
            1
        },
    )
}

/// Matrices of fewer rows take one row a threadgroup ([`mvk_variant`]).
const MVK_FEW_ROWS: usize = 1024;

/// Matrices of this many rows or more (LM heads) take more rows a threadgroup at 6-8 tokens
/// ([`mvk_table`]): their threadgroups are many enough to keep the GPU busy anyway.
const MVK_TALL: usize = 32768;

/// How a multi-token matvec kernel runs its tokens (the shader's `H`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MvkKind {
    /// Exactly the class's tokens (or sweeps of 8 for 16), each chunk's quants decoded as floats.
    Float = 0,
    /// The same with the quants as half (half the registers, a conversion at each use).
    Half = 1,
    /// Sweeps of 4 tokens bounded by the step's count, finished token by token, float quants.
    Sweeps = 2,
    /// As `Float`, the quants kept packed as stored and unpacked at each use (Q8_0, Q4_K: see
    /// [`MvFmt::packs`]), so that more rows fit in the registers.
    Packed = 3,
    /// `Packed` Q4_K quants unpacked through half precision (`WQ4KQ`: each nibble pair or'd
    /// into the mantissas of two halves of 1024, 1024 taken off, the exact values): fewer
    /// integer conversions at each use, the same products.
    PackedH = 4,
    /// NVFP4, Q8_0, IQ4_XS, Q4_K, Q6_K and oxinfer Q4 on SIMD-group matrices, every row its one-token kernel's bits
    /// (`mvk_mma` in the shader): 8 rows a threadgroup, the tokens 8 a tile, where an f32
    /// multiply-accumulate is a chain of fused multiply-adds ([`mma_chains`]).
    Mma = 5,
    /// Rows of one chunk a lane (up to 8 tokens): each token's sums reduced over the SIMD-group
    /// as soon as they are computed (`mvk_one` in the shader), with float, half or packed quants.
    OneF = 6,
    OneH = 7,
    OneP = 8,
}

impl MvkKind {
    /// By value.
    const ALL: [MvkKind; 9] = [
        MvkKind::Float,
        MvkKind::Half,
        MvkKind::Sweeps,
        MvkKind::Packed,
        MvkKind::PackedH,
        MvkKind::Mma,
        MvkKind::OneF,
        MvkKind::OneH,
        MvkKind::OneP,
    ];
    fn suffix(self) -> &'static str {
        ["", "h", "s", "p", "q", "w", "o", "oh", "op"][self as usize]
    }
    /// Token count baked into the compiled kernel. The sweep loop reads
    /// `q.ntok` and uses one token's reduction storage whatever its length.
    /// The matrix loop needs one tile up to eight tokens and two above
    /// that. Share those pipelines across all the step sizes they cover.
    fn kernel_tokens(self, tt: usize) -> usize {
        match self {
            MvkKind::Sweeps => 16,
            MvkKind::Mma => tt.max(8),
            _ => tt,
        }
    }
    /// The kinds reduced token by token (`mvk_one` in the shader).
    pub(crate) fn per_token(self) -> bool {
        matches!(self, MvkKind::OneF | MvkKind::OneH | MvkKind::OneP)
    }
    /// Whether the format's kernels have this kind.
    fn ok(self, fmt: MvFmt) -> bool {
        match self {
            MvkKind::Packed | MvkKind::OneP => fmt.packs(),
            MvkKind::PackedH => fmt == MvFmt::Gguf(GgmlType::Q4_K),
            MvkKind::Mma => matches!(
                fmt,
                MvFmt::Q4
                    | MvFmt::Bf16
                    | MvFmt::Gguf(GgmlType::NVFP4 | GgmlType::Q4_K | GgmlType::Q8_0 | GgmlType::IQ4_XS | GgmlType::Q6_K)
            ),
            _ => true,
        }
    }
}

/// [`mvk_variant`] by format, row length (`long`: lanes take two chunks or more), SIMD-groups per
/// row and token class, as measured on an M5 Max (`decode_mvk_bench` over every variant, 2 to
/// 16 tokens, 4096 x 4096, 12288 x 4096 and 4096 x 12288 on 4 SIMD-groups, Inkling-2-Mini's
/// 3072 x 2304 and 2304 x 3072 on one). Two rows a threadgroup pay where each lane streams
/// several chunks for many tokens (the x loads they share) and for the 8-bit and wider formats;
/// one row where its registers would cost more. Half rows pay for Q4_0 / oxinfer Q4 on 4
/// SIMD-groups and the K-quants of long rows; float rows for Q5_K (its merged fifth bit) and
/// Q8_0 at 4 tokens or more.
fn mvk_table(fmt: MvFmt, long: bool, tall: bool, ks: usize, tt: usize) -> (usize, MvkKind) {
    use GgmlType::*;
    use MvkKind::*;
    if let Some(v) = mvk_table_m3(fmt, long, tall, ks, tt) {
        return v;
    }
    let many = tt >= 6;
    let h = |half: bool| if half { Half } else { Float };
    if tt > 8 {
        return match fmt {
            MvFmt::Q4 | MvFmt::Gguf(Q4_0) => (2, Sweeps),
            MvFmt::Gguf(Q8_0) if ks == 1 => (2, Sweeps),
            MvFmt::Gguf(Q8_0) => (2, Float),
            // Q5_K (DeepSeek V4.1's dense matrices: 32768 x 1280, 1024 x 4096, 5120 x 8192; and
            // 4096 / 12288 square and wide, 3072 x 2304): sweeps of 4 on two rows, 10-20% faster
            // than sweeps of 8 at 11 and 16 tokens (`decode_mvk_bench`).
            MvFmt::Gguf(Q5_K) => (2, Sweeps),
            // Sweeps of 8 tokens (see `mvk_body`).
            _ => (if ks == 1 { 1 } else { 2 }, Half),
        };
    }
    // Rows of one chunk a lane on several SIMD-groups (4096 values on 4), 6 to 8 tokens: each
    // token reduced as it comes (`MvkKind::OneF`; 4096 x 4096 at 8 tokens: Q8_0 92 -> 63 us, Q4_K
    // 90 -> 78, Q4_0 80 -> 72).
    // LM heads (151936 x 4096) at 6-8 tokens: more rows a threadgroup (8 tokens: Q6_K 4874 ->
    // 2762 us, Q4_K 4894 -> 2975, Q8_0 2952 -> 2640).
    if !long && tall && ks > 1 && many {
        match fmt {
            MvFmt::Gguf(Q8_0 | Q4_K) => return (4, OneP),
            MvFmt::Gguf(Q6_K) => return (2, OneH),
            _ => {}
        }
    }
    if !long && ks > 1 && many {
        match fmt {
            MvFmt::Gguf(Q8_0) => return (2, OneF),
            MvFmt::Gguf(Q4_K | Q4_0) => return (1, OneF),
            MvFmt::Gguf(Q6_K) => return (1, Half),
            _ => {}
        }
    }
    match fmt {
        MvFmt::Q4 | MvFmt::Gguf(Q4_0) if ks == 1 => (1, Float),
        MvFmt::Gguf(Q4_0) if !long && tt <= 2 => (1, OneF),
        MvFmt::Q4 | MvFmt::Gguf(Q4_0) => (if long && many { 2 } else { 1 }, Half),
        MvFmt::Gguf(Q4_K) if ks == 1 => (1, Float),
        MvFmt::Gguf(Q4_K) if !long && tt <= 2 => (2, OneP),
        // Long Q4_K rows at 6-8 tokens: packed quants (4096 x 12288, 8 tokens: 353 -> 303 us).
        MvFmt::Gguf(Q4_K) if long && many => (2, Packed),
        // Long Q8_0 rows at 6-8 tokens: four packed rows (4096 x 12288, 8 tokens: 329 -> 298 us).
        MvFmt::Gguf(Q8_0) if long && many && ks > 1 => (4, Packed),
        MvFmt::Gguf(Q6_K) if !long && ks > 1 && tt > 2 => (1, Half),
        // Long Q5_K rows at 6-8 tokens: sweeps of 4 on two rows (5120 x 8192: 8 tokens 306 ->
        // 277 us, 6 tokens 233 -> 215; 4096 x 12288: 357 -> 334, 278 -> 261).
        MvFmt::Gguf(Q5_K) if long && many => (2, Sweeps),
        MvFmt::Gguf(Q4_K | Q5_K) => (if long && many { 2 } else { 1 }, h(long)),
        MvFmt::Gguf(Q6_K) => (if ks == 1 { 1 } else { 2 }, Half),
        MvFmt::Gguf(Q8_0) if ks == 1 || tt <= 2 => (1, Half),
        MvFmt::Gguf(Q8_0) => (2, Float),
        MvFmt::Q8 => (2, Half),
        MvFmt::Bf16 | MvFmt::Gguf(F16) => (if !long && tt <= 6 { 1 } else { 2 }, Float),
        _ => (2, Float),
    }
}

/// [`mvk_table`]'s choices on M3-class GPUs ([`crate::metal::GpuClass::M3`]) where they differ,
/// rows split over several SIMD-groups at 3 to 8 tokens (`decode_mvk_bench` over every variant on
/// an M3 Ultra: 4096 x 4096, 2048 x 4096, 8192 x 2048, 4096 x 12288 and 12288 x 4096). The rows
/// of one chunk a lane take the kinds reduced token by token, one row a threadgroup for the 8-bit
/// and 6-bit formats (Q8_0 2048 x 4096, 4 tokens: 61 -> 33 us; Q6_K 2048 x 4096: 43 -> 31), packed
/// Q4_K rows (2048 x 4096, 4 tokens: 41 -> 36 us on four rows); long rows take packed quants.
fn mvk_table_m3(fmt: MvFmt, long: bool, tall: bool, ks: usize, tt: usize) -> Option<(usize, MvkKind)> {
    use GgmlType::*;
    use MvkKind::*;
    if crate::metal::gpu_class() != crate::metal::GpuClass::M3 || ks == 1 || tall || !(3..=8).contains(&tt) {
        return None;
    }
    let many = tt >= 6;
    Some(match (fmt, long) {
        (MvFmt::Gguf(Q8_0), false) => (1, OneH),
        (MvFmt::Gguf(Q8_0), true) if !many => (2, Packed),
        (MvFmt::Gguf(Q6_K), false) if tt >= 4 => (1, OneH),
        (MvFmt::Gguf(Q6_K), true) if tt == 3 => (1, Half),
        (MvFmt::Gguf(Q4_K), false) => (if many { 4 } else { 1 }, OneP),
        (MvFmt::Gguf(Q4_K), true) => (2, Packed),
        _ => return None,
    })
}

/// A weight format with a decode matvec kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MvFmt {
    Bf16,
    Q8,
    Q4,
    Gguf(GgmlType),
}

impl MvFmt {
    pub(crate) fn of(w: &WeightRef) -> Option<MvFmt> {
        Some(match w {
            WeightRef::Bf16(_) => MvFmt::Bf16,
            WeightRef::Q8(_) => MvFmt::Q8,
            WeightRef::Q4(_) => MvFmt::Q4,
            WeightRef::Gguf(g) if GGUF_GPU_TYPES.contains(&g.kind) => MvFmt::Gguf(g.kind),
            WeightRef::Gguf(_) => return None,
        })
    }
    /// [`Self::of`], and NVFP4 blocks with their one tensor-wide factor (`mv_NVFP4_*`:
    /// Muse Glimmer's and Ripple's NVFP4 releases) in rows of whole blocks of 64. Only the
    /// plans' matvecs and the few-rows products take those: the routed experts' tables
    /// carry no factor, so [`Self::of`] stays without them.
    pub(crate) fn of_dense(w: &WeightRef, n_in: usize) -> Option<MvFmt> {
        match w {
            WeightRef::Gguf(g) if g.kind == GgmlType::NVFP4 => {
                (nvfp4_mv_on() && super::fp8_ok(g) && n_in.is_multiple_of(64)).then_some(MvFmt::Gguf(GgmlType::NVFP4))
            }
            _ => Self::of(w),
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            MvFmt::Bf16 => "bf",
            MvFmt::Q8 => "q8",
            MvFmt::Q4 => "q4",
            MvFmt::Gguf(k) => k.name(),
        }
    }
    /// The instantiation macro call for this format.
    fn instantiate(self, nr: usize, ks: usize) -> String {
        let n = format!("mv_{}_{nr}_{ks}", self.name());
        match self {
            MvFmt::Bf16 => format!("MV_RAW({n}, MBf, X16, 16, {nr}, {ks})"),
            MvFmt::Q8 => format!("MV_Q8({n}, {nr}, {ks})"),
            MvFmt::Q4 => format!("MV_Q4({n}, {nr}, {ks})"),
            MvFmt::Gguf(k) => match k {
                GgmlType::F16 => format!("MV_RAW({n}, MF16, X16, 16, {nr}, {ks})"),
                GgmlType::MLX8 => format!("MV_RAW({n}, MMLX8, X16, 16, {nr}, {ks})"),
                GgmlType::Q4_0 => format!("MV_RAW({n}, MQ4_0, X32, 32, {nr}, {ks})"),
                GgmlType::Q8_0 => format!("MV_RAW({n}, MQ8_0, X32, 32, {nr}, {ks})"),
                GgmlType::Q4_K => format!("MV_RAW({n}, MQ4_K, XKQ, 32, {nr}, {ks})"),
                GgmlType::Q5_K => format!("MV_RAW({n}, MQ5_K, XKQ, 32, {nr}, {ks})"),
                GgmlType::Q6_K => format!("MV_RAW({n}, MQ6_K, X6, 32, {nr}, {ks})"),
                GgmlType::IQ4_XS => format!("MV_IQ4({n}, {nr}, {ks})"),
                GgmlType::Q2_0 | GgmlType::PQ2_0 | GgmlType::PTQ1_0 => format!("MV_RAW({n}, M{}, X32, 32, {nr}, {ks})", k.name()),
                GgmlType::F32 => format!("MV_GEN({n}, F32W2, {nr}, {ks})"),
                GgmlType::NVFP4 => format!("MV_NV({n}, {nr}, {ks})"),
                k => format!("MV_GEN({n}, {}W, {nr}, {ks})", k.name()),
            },
        }
    }
    /// The single-token instantiation: [`Self::instantiate`], with the 1-bit grid formats of
    /// DeepSeek V4.1's experts on dot products of their own (`MIQ1_S`, `MIQ1_M`) rather than the
    /// GEMM dequantizer.
    fn instantiate_mv(self, nr: usize, ks: usize) -> String {
        match self {
            MvFmt::Gguf(k @ (GgmlType::IQ1_S | GgmlType::IQ1_M)) => {
                format!("MV_RAW(mv_{}_{nr}_{ks}, M{}, X32, 32, {nr}, {ks})", k.name(), k.name())
            }
            MvFmt::Gguf(k @ (GgmlType::IQ2_XXS | GgmlType::IQ2_S)) if iq2_dots() => {
                format!("MV_RAW(mv_{}_{nr}_{ks}, MX{}, X32, 32, {nr}, {ks})", k.name(), k.name())
            }
            _ => self.instantiate(nr, ks),
        }
    }
    /// The multi-token instantiation (up to `tt` tokens; see `mvk_body` in the shader).
    fn instantiate_k(self, nr: usize, ks: usize, tt: usize, kind: MvkKind, g: MvkGeo) -> String {
        // The SIMD-group matrix kernels with a macro of their own (`mvk_mma`).
        let mma = match self {
            MvFmt::Bf16 => Some("MVK_BFM"),
            MvFmt::Gguf(GgmlType::Q8_0) => Some("MVK_Q80M"),
            MvFmt::Gguf(GgmlType::Q4_K) => Some("MVK_Q4KM"),
            MvFmt::Gguf(GgmlType::Q6_K) => Some("MVK_Q6KM"),
            MvFmt::Gguf(GgmlType::IQ4_XS) => Some("MVK_IQ4M"),
            MvFmt::Q4 => Some("MVK_Q4M"),
            _ => None,
        };
        if let (MvkKind::Mma, Some(mac)) = (kind, mma) {
            return format!("{mac}({}, {ks}, {tt}, {}, {})", self.mvk_name(nr, ks, tt, kind, g), g.g, g.c);
        }
        // (The one-token kernel's weight type: the same chunk arithmetic, see `wdot`.)
        let one = self.instantiate_mv(nr, ks);
        let (mac, rest) = one.split_once('(').unwrap();
        let rest =
            rest.strip_suffix(')')
                .unwrap()
                .replacen(&format!("mv_{}_{nr}_{ks}", self.name()), &self.mvk_name(nr, ks, tt, kind, g), 1);
        format!("{}({rest}, {tt}, {}, {}, {})", mac.replacen("MV_", "MVK_", 1), kind as u8, g.g, g.c)
    }
    fn mvk_name(self, nr: usize, ks: usize, tt: usize, kind: MvkKind, g: MvkGeo) -> String {
        let tt = kind.kernel_tokens(tt);
        format!("mvk_{}_{nr}_{ks}_{tt}{}{}", self.name(), kind.suffix(), g.suffix())
    }
    /// The kernel's weight type, x chunk type and chunk size, and the `MKX_` constructor of the
    /// weight type from an expert table entry `e`.
    pub(crate) fn kernel_types(self) -> (String, &'static str, usize, String) {
        let raw = |t: &str, x: &'static str, ch: usize| (t.to_string(), x, ch, format!("{t}{{ (e).q, p.gpr }}"));
        let gen_ = |w: String| {
            (
                format!("MGen<{w}>"),
                "X32",
                32,
                format!("MGen<{w}>{{ {w}{{ {{ (e).q, p.gpr }} }} }}"),
            )
        };
        match self {
            MvFmt::Bf16 => raw("MBf", "X16", 16),
            MvFmt::Q8 => (
                "MQ8".into(),
                "X16",
                16,
                "MQ8{ (device const char*)(e).q, (device const float*)(e).s, p.n_in }".into(),
            ),
            MvFmt::Q4 => (
                "MQ4".into(),
                "X32",
                32,
                "MQ4{ (e).q, (device const half*)(e).s, p.n_in, (device const ushort*)(e).o, p.gpr, p.gk }".into(),
            ),
            MvFmt::Gguf(k) => match k {
                GgmlType::F16 => raw("MF16", "X16", 16),
                GgmlType::MLX8 => raw("MMLX8", "X16", 16),
                GgmlType::Q4_0 => raw("MQ4_0", "X32", 32),
                GgmlType::Q8_0 => raw("MQ8_0", "X32", 32),
                GgmlType::Q4_K => raw("MQ4_K", "XKQ", 32),
                GgmlType::Q5_K => raw("MQ5_K", "XKQ", 32),
                GgmlType::Q6_K => raw("MQ6_K", "X6", 32),
                GgmlType::F32 => gen_("F32W2".into()),
                GgmlType::IQ1_S => raw("MIQ1_S", "X32", 32),
                GgmlType::IQ1_M => raw("MIQ1_M", "X32", 32),
                GgmlType::Q2_0 => raw("MQ2_0", "X32", 32),
                GgmlType::PQ2_0 => raw("MPQ2_0", "X32", 32),
                GgmlType::PTQ1_0 => raw("MPTQ1_0", "X32", 32),
                // (No expert kernel reads it: `MvFmt::of` gives no NVFP4. The factor at `s`.)
                GgmlType::NVFP4 => (
                    "MGen<NvfW>".into(),
                    "X32",
                    32,
                    "MGen<NvfW>{ NvfW{ (e).q, *(device const float*)(e).s, (p.n_in / 64) * 36 } }".into(),
                ),
                k => gen_(format!("{}W", k.name())),
            },
        }
    }
    /// [`Self::kernel_types`] of the expert kernels on tiled copies (`mvxt_<fmt>_<rows>`, see
    /// `MetalBackend::tiled_experts`): the raw types' `<type>T` twins, the dequantizer of the
    /// others (which reads the layout from `GG_TILED` in `p.gpr` itself). None: no such kernels
    /// (formats the copies do not take).
    pub(crate) fn tiled_kernel_types(self) -> Option<(String, &'static str, usize, String)> {
        use GgmlType::*;
        let MvFmt::Gguf(k) = self else { return None };
        // (The ternary dots read plain rows only.)
        if !super::GGUF_MMA_TYPES.contains(&k) || matches!(k, F8E4M3 | NVFP4 | Q2_0 | PQ2_0 | PTQ1_0) {
            return None;
        }
        let (t, x, ch, mk) = self.kernel_types();
        Some(match k {
            F16 | Q4_0 | Q8_0 | Q4_K | Q5_K | Q6_K | IQ1_S | IQ1_M => {
                (format!("{t}T"), x, ch, format!("{t}T{{ (e).q, p.gpr & ~GG_TILED }}"))
            }
            _ => (t, x, ch, mk),
        })
    }
    /// Values per chunk (one lane's unit of work).
    fn chunk(self) -> usize {
        match self {
            MvFmt::Bf16 | MvFmt::Q8 | MvFmt::Gguf(GgmlType::F16 | GgmlType::MLX8) => 16,
            _ => 32,
        }
    }
    /// Whether `mvh_<fmt>_<L>` exists (see `dec_hc_up`): the specialized formats whose x chunks
    /// are plain values (not the K-quants' chunks with their sums).
    pub(crate) fn mvh(self) -> bool {
        self.specialized() && !matches!(self, MvFmt::Gguf(GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K))
    }
    /// Whether the multi-token kernels have a packed form ([`MvkKind::Packed`]).
    pub(crate) fn packs(self) -> bool {
        matches!(self, MvFmt::Q4 | MvFmt::Gguf(GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::NVFP4))
    }
    fn specialized(self) -> bool {
        !matches!(self, MvFmt::Gguf(k) if !matches!(k, GgmlType::F16 | GgmlType::MLX8 | GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS | GgmlType::Q2_0 | GgmlType::PQ2_0 | GgmlType::PTQ1_0))
    }
}

/// Whether the IQ2_XXS / IQ2_S decode matvecs take the routed experts' dots of their own
/// (`MXIQ2_XXS`, `MXIQ2_S`: grid entries with their signs applied as bytes) rather than the GEMM
/// dequantizer (`OXINFER_METAL_IQ2_DOTS=0`). Read as the kernels' source is made.
fn iq2_dots() -> bool {
    std::env::var("OXINFER_METAL_IQ2_DOTS").map_or(true, |v| v != "0")
}

pub(crate) fn all_formats() -> impl Iterator<Item = MvFmt> {
    [MvFmt::Bf16, MvFmt::Q8, MvFmt::Q4]
        .into_iter()
        .chain(GGUF_GPU_TYPES.into_iter().map(MvFmt::Gguf))
}

/// The decode kernels (`metal_decode.metal`); `OXINFER_DECODE_SRC=FILE` takes them from a file
/// instead (kernel work without a rebuild, as `OXINFER_INKLING_METAL`).
pub(crate) fn decode_src() -> String {
    let src = std::env::var("OXINFER_DECODE_SRC")
        .ok()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .unwrap_or_else(|| SRC.to_string());
    iq1s_half_grid() + &mxfp4_half_pairs() + &src
}

/// The decode kernels written by hand, with the sparse-attention ones: what the matvec
/// instantiations of a weight format are compiled after ([`format_kernels_src`]).
pub(crate) fn shader_prefix() -> String {
    let mut s = decode_src();
    s.push_str(QSA_SRC);
    s
}

/// The weight formats with matvec kernels of their own, by the name their kernels carry:
/// [`all_formats`]' and MXFP4 (routed experts only).
pub(crate) fn kernel_formats() -> impl Iterator<Item = &'static str> {
    all_formats().map(MvFmt::name).chain(["MXFP4", "NVFP4"])
}

/// The format whose matvec kernels `kernel` is one of, by its name (`mv_Q4_K_2_4`,
/// `mvx_q8_pair`, `mvxt_Q6_K_64x4_sum`: the format between underscores, the longest that
/// fits), if it is of the families [`format_kernels_src`] instantiates.
pub(crate) fn format_of_kernel(kernel: &str) -> Option<&'static str> {
    if kernel.starts_with("dec_nvfp4_act") {
        return Some(NVFP4_ACT);
    }
    let (family, rest) = kernel.split_once('_')?;
    if !matches!(family, "mv" | "mvx" | "mvxt" | "mvxd" | "mvs" | "mvh" | "mvt" | "mvk") {
        return None;
    }
    kernel_formats()
        .filter(|&n| {
            rest.strip_prefix(n)
                .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with('_'))
        })
        .max_by_key(|n| n.len())
}

/// The matvec kernels of one weight format (a name of [`kernel_formats`]), instantiated from
/// the templates of [`shader_prefix`]: a library of its own, compiled when a model first
/// asks for a kernel of the format (`MetalBackend::named_pipeline`). Each format's source
/// is always this, whole, whatever the model: its library is the same code for every model
/// that has the format.
pub(crate) fn format_kernels_src(format: &str) -> Option<String> {
    if format == NVFP4_ACT {
        return Some(NVFP4_ACT_SRC.to_string());
    }
    let mut s = String::new();
    // MXFP4 has the routed-expert kernels only (no decode matvec: it is not in `all_formats`).
    if format == "MXFP4" {
        let (nrp, nrs) = MXFP4_ROWS;
        s.push_str("#define MKD_MXFP4(e) MXMXFP4{ (e).q, p.gpr }\n");
        let _ = writeln!(s, "MVXD(mvxd_MXFP4, MXMXFP4, X32, 32, MKD_MXFP4, {nrp}, {nrs})");
        return Some(s);
    }
    // NVFP4 has the plans' matvecs only (`MvFmt::of_dense`): no expert kernels.
    let nvfp4 = MvFmt::Gguf(GgmlType::NVFP4);
    let f = all_formats().chain([nvfp4]).find(|f| f.name() == format)?;
    // MoE experts: `mvx_<fmt>_pair` / `_sum`.
    let (t, x, ch, mk) = f.kernel_types();
    let n = f.name();
    if f != nvfp4 {
        let _ = writeln!(s, "#define MKX_{n}(e) {mk}");
        let _ = writeln!(s, "MVX(mvx_{n}, {t}, {x}, {ch}, MKX_{n})");
        let _ = writeln!(s, "MVXQ(mvx_{n}, {t}, {x}, {ch}, MKX_{n})");
        // Several tokens' expert sums in one dispatch (multi-token steps): `mvx_<fmt>_bsum`.
        let _ = writeln!(s, "MVXB(mvx_{n}, {t}, {x}, {ch}, MKX_{n})");
        if short_sum_format(f) {
            let _ = writeln!(s, "MVXS(mvx_{n}, {t}, {x}, {ch}, MKX_{n})");
        }
    }
    // The same on tiled copies, of each geometry: `mvxt_<fmt>_<rows>x<groups>_pair` / `_sum`.
    if let Some((t, x, ch, mk)) = f.tiled_kernel_types() {
        let _ = writeln!(s, "#define MKXT_{n}(e) {mk}");
        for (r, k) in XT_GEOS {
            let _ = writeln!(s, "MVXT(mvxt_{n}_{r}x{k}, {t}, {x}, {ch}, MKXT_{n}, {r}, {k})");
            let _ = writeln!(s, "MVXTB(mvxt_{n}_{r}x{k}, {t}, {x}, {ch}, MKXT_{n}, {r}, {k})");
        }
    }
    // DeepSeek V4.1's routed experts on dots of their own: `mvxd_<fmt>_pair` / `_sum`.
    if let Some((nrp, nrs)) = mvxd_rows(f) {
        let _ = writeln!(s, "#define MKD_{n}(e) MX{n}{{ (e).q, p.gpr }}");
        let x = if matches!(f, MvFmt::Gguf(GgmlType::IQ1_S | GgmlType::IQ1_M)) {
            "X32S"
        } else {
            "X32"
        };
        let _ = writeln!(s, "MVXD(mvxd_{n}, MX{n}, {x}, 32, MKD_{n}, {nrp}, {nrs})");
    }
    for &(nr, ks) in &MV_VARIANTS {
        if f.specialized() || (nr, ks) == (2, 4) {
            let _ = writeln!(s, "{}", f.instantiate_mv(nr, ks));
        }
    }
    // Short rows: `mvs_<fmt>_<L>` (see `mv_short`), and the hyper-connection read's up
    // projections `mvh_<fmt>_<L>` (see `dec_hc_up`).
    if f.specialized() {
        for l in MVS_LANES {
            let one = f.instantiate_mv(l, MVS_KS);
            let name = format!("mv_{n}_{l}_{MVS_KS}");
            let _ = writeln!(s, "{}", one.replacen("MV_", "MVS_", 1).replacen(&name, &format!("mvs_{n}_{l}"), 1));
            if f.mvh() {
                let _ = writeln!(s, "{}", one.replacen("MV_", "MVH_", 1).replacen(&name, &format!("mvh_{n}_{l}"), 1));
            }
        }
    }
    if f == MvFmt::Gguf(GgmlType::Q8_0) {
        let _ = writeln!(s, "MVH_Q80M(mvh_Q8_0_8m)");
    }
    // A few rows at once (`mvt_<fmt>_1_<ks>`, see `MetalBackend::mvt_pipe`).
    for ks in [1, 2, 4] {
        let name = format!("mvt_{n}_1_{ks}");
        let _ = match f {
            MvFmt::Bf16 => writeln!(s, "MVT_RAW({name}, MBf, X16, 16, 1, {ks})"),
            MvFmt::Gguf(GgmlType::MLX8) => writeln!(s, "MVT_RAW({name}, MMLX8, X16, 16, 1, {ks})"),
            MvFmt::Q8 => writeln!(s, "MVT_Q8({name}, 1, {ks})"),
            MvFmt::Q4 => writeln!(s, "MVT_Q4({name}, 1, {ks})"),
            MvFmt::Gguf(GgmlType::F32) => writeln!(s, "MVT_LOAD({name}, F32W2, 1, {ks})"),
            MvFmt::Gguf(GgmlType::NVFP4) => writeln!(s, "MVT_NV({name}, 1, {ks})"),
            MvFmt::Gguf(k) => writeln!(s, "MVT_LOAD({name}, {}W, 1, {ks})", k.name()),
        };
    }
    // Multi-token: the SIMD-group splits of the single-token variants (the same per-row
    // arithmetic), more rows per threadgroup (each x chunk loaded once for them).
    for ks in [1, 2, 4] {
        if f.specialized() || ks == 4 {
            let mut kernels = Vec::new();
            for tt in MVK_CLASSES {
                // The variants of short and long rows (decode_mvk_bench: all of them).
                let mut vs: Vec<(usize, MvkKind, MvkGeo)> = if mvk_all_for(f, tt) {
                    let gs = mvk_bench_list("OXINFER_MVK_GS", "1");
                    let ks_ = mvk_bench_list("OXINFER_MVK_H", "0,1,2,3,6,7,8");
                    let mut v = Vec::new();
                    for nr in mvk_bench_list("OXINFER_MVK_NR", "1,2,4") {
                        for &k in &ks_ {
                            for &g in &gs {
                                let k = MvkKind::ALL[k.min(8)];
                                let cs = match k {
                                    _ if k.per_token() => 1..=MVK_MAX_C,
                                    MvkKind::Mma => 1..=4,
                                    _ => 1..=1,
                                };
                                for c in cs {
                                    let g = MvkGeo { g, c };
                                    if g.valid(nr, ks, tt, k) && k.ok(f) {
                                        v.push((nr, k, g));
                                    }
                                }
                            }
                        }
                    }
                    v
                } else {
                    let chunk = f.chunk() * 32 * ks;
                    let few = MVK_FEW_ROWS - 1;
                    (1..=MVK_MAX_C + 1)
                        .map(|c| c * chunk)
                        .flat_map(|n_in| {
                            [false, true].into_iter().flat_map(move |pair| {
                                let v = |n_out| mvk_variant_with(f, n_out, n_in, ks, tt, pair, false);
                                [
                                    v(MVK_FEW_ROWS),
                                    v(few),
                                    v(MVK_TALL),
                                    v(MVK_M3_ROWS[0] - 1),
                                    v(MVK_M3_ROWS[0]),
                                    v(MVK_M3_ROWS[1]),
                                    v(MVK_M3_ROWS[2]),
                                    v(2 * MVK_M3_ROWS[2]),
                                ]
                            })
                        })
                        .collect()
                };
                // The SIMD-group matrix kernels, whether or not this device takes them.
                if MvkKind::Mma.ok(f) {
                    for g in [MVK_MMA_GEO, MVK_MMA_MID, MVK_MMA_FEW] {
                        if g.valid(8, ks, tt, MvkKind::Mma) {
                            vs.push((8, MvkKind::Mma, g));
                        }
                    }
                }
                kernels.extend(vs.into_iter().map(|(nr, kind, g)| (kind.kernel_tokens(tt), nr, kind, g)));
            }
            kernels.sort_unstable_by_key(|&(tt, nr, kind, g)| (tt, nr, kind as u8, g));
            kernels.dedup();
            for (tt, nr, kind, g) in kernels {
                let _ = writeln!(s, "{}", f.instantiate_k(nr, ks, tt, kind, g));
            }
        }
    }
    Some(s)
}

/// The decode kernels that follow the matvec instantiations in the one-library source: the
/// fast verification matmuls, the flash prefill attention, the state-space kernels.
pub(crate) fn shader_tail() -> String {
    let mut s = String::new();
    s.push_str(sampling::SRC);
    // The sources appended after these (the matrix-unit GEMMs) keep the default (fast) math.
    s.push_str("#pragma clang fp reassociate(on)\n");
    // Fast verification matmuls (`fv_<fmt>_<tokens>`).
    s.push_str(FV_SRC);
    for f in FV_FORMATS {
        let (w, mk) = fv_types(f);
        if let MvFmt::Gguf(_) = f {
            let _ = writeln!(s, "#define {mk}(W, S, O, WO, SO, OO) {w}{{ {{ (W) + (WO), p.gpr }} }}");
        }
        for tt in MVK_TOKENS {
            for ksg in FV_KSG.into_iter().filter(|&k| fv_ksg_fits(k, tt)) {
                let _ = writeln!(s, "FV_INST({}, {w}, {mk}, {tt}, {ksg})", fv_name(f, false, tt, ksg));
                if f == MvFmt::Q4 {
                    let _ = writeln!(s, "FV_INST({}, Q4A, FV_MK_Q4A, {tt}, {ksg})", fv_name(f, true, tt, ksg));
                }
            }
        }
    }
    s.push_str(PFF_SRC);
    s.push_str(SSD_SRC);
    s
}

/// The decode kernels' source with every format's matvec instantiations: the one library
/// of `OXINFER_METAL_LIBRARIES=one` (what every start compiled before the formats had
/// libraries of their own).
pub(crate) fn shader_src() -> String {
    let mut s = shader_prefix();
    // (MXFP4 first, then the formats in order, as the source always had them.)
    s.push_str(&format_kernels_src("MXFP4").unwrap_or_default());
    for f in all_formats() {
        s.push_str(&format_kernels_src(f.name()).unwrap_or_default());
    }
    s.push_str(&format_kernels_src("NVFP4").unwrap_or_default());
    s.push_str(&shader_tail());
    s
}

/// The weight loader type of a format for the fast matmuls and its constructor macro.
fn fv_types(f: MvFmt) -> (String, String) {
    match f {
        MvFmt::Bf16 => ("BfW".into(), "FV_MK_BF".into()),
        MvFmt::Q8 => ("Q8W".into(), "FV_MK_Q8".into()),
        MvFmt::Q4 => ("Q4W".into(), "FV_MK_Q4".into()),
        MvFmt::Gguf(k) => (
            if k == GgmlType::F32 {
                "F32W2".to_string()
            } else {
                format!("{}W", k.name())
            },
            format!("FV_MK_{}", k.name()),
        ),
    }
}

impl MetalBackend {
    /// Whether the plans built now keep half rows in the device's KV copies (`gpu_kv=f16`, the
    /// default, on GPUs with matrix units, or [`kv_half_any`]; QSA caches stay f32).
    pub(super) fn kv_half_on(&self) -> bool {
        crate::gpu::kv_half_enabled() && ((pf_flash() && pf_mma_attn() && self.mma().is_some_and(|m| m.units)) || kv_half_any())
    }

    /// Whether the plans built now keep q8 head rows in the device's KV copies (`gpu_kv=q8`,
    /// opt-in; on every GPU: the prefill plans attend over them with the SIMD-group kernels
    /// `pff_q_*` / `pffs_q_*`, which need no matrix units; not with
    /// [`crate::gpu::exact_attention`], and not QSA caches nor caches of head rows that are not
    /// whole blocks of 32, [`MetalPlan::kv_q8`]).
    pub(super) fn kv_q8_on(&self) -> bool {
        crate::gpu::kv_q8_enabled() && !crate::gpu::exact_attention()
    }

    /// The fast matmul of a weight for up to `tt` tokens (one of [`MVK_TOKENS`]), and its rows
    /// per threadgroup.
    fn fv_pipe(&self, w: &MvWeight, tt: usize) -> Option<(Id, usize, usize)> {
        if !FV_FORMATS.contains(&w.fmt) {
            return None;
        }
        let ksg = fv_ksg(w.n_out, tt);
        Some((self.named_pipeline(&fv_name(w.fmt, w.gk != 0, tt, ksg))?, FV_ROWS, 32 * ksg))
    }
}

const FV_SRC: &str = include_str!("metal_fastv.metal");
/// The quantizer of an NVFP4 MLP's inputs (`dec_nvfp4_act`, `dec_nvfp4_act_t`; `Ew::Nvfp4Act`),
/// a library of its own like a weight format's ([`format_kernels_src`] of [`NVFP4_ACT`]): only
/// a model with such MLPs compiles it.
const NVFP4_ACT_SRC: &str = include_str!("metal_nvfp4_act.metal");
pub(super) const NVFP4_ACT: &str = "NVFP4ACT";
/// Whether plans take [`crate::gpu::decode::Ew::Nvfp4Act`]. On: the kernel is the CPU's
/// function bit for bit (`dec_nvfp4_act_is_the_definition`). `OXINFER_METAL_NVFP4_ACT=0`
/// declines a plan with the op, and the model's passes are then the host's.
/// Whether NVFP4 blocks have the plans' matvecs (`mv_NVFP4_*`, float32 products of the stored
/// codes, scales and factor). On; `OXINFER_METAL_NVFP4_MV=0` declines them, and a model of such
/// matrices then has no plan on the device, as before the kernels existed.
pub(crate) fn nvfp4_mv_on() -> bool {
    std::env::var("OXINFER_METAL_NVFP4_MV").map_or(true, |v| v != "0")
}

pub(crate) fn nvfp4_act_on() -> bool {
    std::env::var("OXINFER_METAL_NVFP4_ACT").map_or(true, |v| v != "0")
}
/// Prefill attention on the SIMD-group matrices (`pff_<head dim>`, `MOp::PfFlash`).
const PFF_SRC: &str = include_str!("metal_pfflash.metal");
/// Mamba-2's chunked scan for prefill plans (`pf_ssd_chunk`, `pf_ssd_state`; `MOp::Mamba2::ssd`).
const SSD_SRC: &str = include_str!("metal_ssd.metal");
/// Tokens per chunk of `pf_ssd_*` (`SSD_L`), rows of state per threadgroup of `pf_ssd_state`.
const SSD_L: usize = 64;
const SSD_RB: usize = 16;
/// Whether prefill plans run Mamba-2's scan chunked on the SIMD-group matrices (`pf_ssd_*`;
/// `OXINFER_PF_SSD=0`: `dec_mamba2_t`, token by token).
fn pf_ssd() -> bool {
    // (Read as each plan is built, so that `pf_ab` can compare.)
    std::env::var("OXINFER_PF_SSD").map_or(true, |v| v != "0")
}
/// Whether `pf_ssd_*` take a Mamba-2 of this shape: heads of 64, state rows a multiple of 64 up
/// to 256.
fn ssd_shape(m: &crate::gpu::decode::Mamba2) -> bool {
    m.hd == 64 && m.ns.is_multiple_of(64) && m.ns <= 256
}
/// Prefill attention on the matrix units (`pfm_*`), compiled with the matrix-unit GEMMs.
pub(crate) const PFM_SRC: &str = include_str!("metal_pfmma.metal");

/// Whether prefill plans run plain causal attention on the SIMD-group matrices (`pff_*`;
/// `OXINFER_PF_FLASH=0`: the per-token decode kernels).
fn pf_flash() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_PF_FLASH").map_or(true, |v| v != "0"))
}
/// The infix of the decode attention kernels over a cache of these rows: `dec_attn_h_*` over
/// half rows, `dec_attn_q_*` over q8 ones, `dec_attn_*` over f32 ones (and the same for
/// `dec_attnr_*`, `dec_attv_*`, `dec_attvr_*`).
fn kv_kt(half: bool, q8: bool) -> &'static str {
    match (half, q8) {
        (_, true) => "q_",
        (true, _) => "h_",
        _ => "",
    }
}

/// Half caches (`gpu_kv=f16`) also on GPUs without matrix units (`OXINFER_GPU_KV_ANY=1`), for
/// tests of the half rows' paths there: the decode, rows and verification plans read them with
/// the SIMD-group kernels (`dec_attn_h_*`), but the prefill plans' attention over half caches
/// runs on the matrix units only, so that their prefill plans are not built (the prompts run as
/// without a prefill plan). Read as each plan is built.
fn kv_half_any() -> bool {
    std::env::var("OXINFER_GPU_KV_ANY").is_ok_and(|v| v == "1")
}
/// Whether prefill plans attend on the matrix units (`pfm_*`, reading the chunk's keys and
/// values as half rows; `OXINFER_PF_MMA_ATTN=0`: the f32 SIMD-group kernels `pff_*`).
fn pf_mma_attn() -> bool {
    // (Read as each plan is built, so that `pf_ab` can compare.)
    std::env::var("OXINFER_PF_MMA_ATTN").map_or(true, |v| v != "0")
}
/// Whether an attention's scores take f32 queries and keys on the matrix units (`pfmq_*`, and
/// heads of 512 the SIMD-group kernel): when they are not scaled down by about 1 / sqrt(hd) (Gemma
/// 3 / 4 normalize q and k and use a scale of 1), half Q and K round them by up to ~1e-2
/// (`OXINFER_PF_MMA_ATTN=2`: half for every model).
fn pf_precise_scores(scale: f32, hd: usize) -> bool {
    scale * scale * hd as f32 > 4.0 && std::env::var("OXINFER_PF_MMA_ATTN").map_or(true, |v| v != "2")
}
/// Whether prefill plans schedule their ops by dependence ([`pf_schedule`]; `OXINFER_PF_REORDER=0`:
/// in graph order, a barrier wherever an op depends on one since the last).
fn pf_reorder() -> bool {
    // (Read as each plan is built, so that `pf_ab` can compare.)
    std::env::var("OXINFER_PF_REORDER").map_or(true, |v| v != "0")
}

/// A graph op's compiled ops for [`pf_schedule`]: (start, end) in the plan's ops, the ranges they
/// read, the ranges they write.
type PfGroup = (usize, usize, Vec<Range>, Vec<Range>);
/// [`pf_schedule`]: a group's segments (its ops between its own barriers), reads and writes.
type PfItem<'a> = (Vec<Vec<MOp>>, &'a [Range], &'a [Range]);

/// Schedules the compiled ops of a prefill plan's graph ops (`groups`: each one's ops as
/// `ops[start..end]`, with the ranges it reads and writes) by their dependences. Each group's
/// ops, cut at their own barriers into segments, go to consecutive stages: first as early as
/// possible (after the last stage of every earlier group it conflicts with: reads what it
/// writes, writes what it reads or writes), then, with [`pf_late`], as late as the groups that
/// depend on it allow. The stages are encoded in order with a barrier between them, so
/// independent chains (a MoE layer's routing and experts, and its dense feed-forward) share
/// stages rather than each step waiting for the other chain's. `split(x)`: how many separate
/// phases the routed experts `x` (`MOp::PfExperts`) run as (0: one op). Ops from `cut` on (the head) keep
/// their place after the rest. Returns the ops and where the head starts.
fn pf_schedule(ops: Vec<MOp>, groups: &[PfGroup], cut: usize, head_from: usize, split: impl Fn(usize) -> u8) -> (Vec<MOp>, usize) {
    let mut slots: Vec<Option<MOp>> = ops.into_iter().map(Some).collect();
    // (segments, reads, writes) of the groups with ops.
    let mut items: Vec<PfItem> = Vec::new();
    for (a, b, r, w) in groups.iter().filter(|g| g.1 <= cut) {
        let mut segs: Vec<Vec<MOp>> = vec![Vec::new()];
        for op in slots[*a..*b].iter_mut().map(|o| o.take().expect("an op in two groups")) {
            match op {
                MOp::Barrier => segs.push(Vec::new()),
                MOp::PfExperts(x, PF_X_ALL) if split(x) > 0 => {
                    segs.extend((0..split(x)).map(|k| vec![MOp::PfExperts(x, k)]));
                    segs.push(Vec::new());
                }
                op => segs.last_mut().unwrap().push(op),
            }
        }
        segs.retain(|s| !s.is_empty());
        if !segs.is_empty() {
            items.push((segs, r, w));
        }
    }
    let conflict = |i: usize, j: usize| {
        let (x, y) = (&items[i], &items[j]);
        overlaps(x.1, y.2) || overlaps(x.2, y.2) || overlaps(x.2, y.1)
    };
    // As soon as possible: after the last stage of every earlier group it depends on.
    let mut first = vec![0usize; items.len()];
    for i in 0..items.len() {
        first[i] = (0..i)
            .filter(|&j| conflict(i, j))
            .map(|j| first[j] + items[j].0.len())
            .max()
            .unwrap_or(0);
    }
    let len = (0..items.len()).map(|i| first[i] + items[i].0.len()).max().unwrap_or(0);
    // Then as late as possible (`pf_late`): right before the first later group that depends on
    // it, so that a chain with slack (the dense feed-forward of a MoE layer) runs beside the
    // longer one's matching steps (the experts' GEMMs) rather than beside its first, small ones.
    if pf_late() {
        for i in (0..items.len()).rev() {
            let end = (i + 1..items.len())
                .filter(|&j| conflict(i, j))
                .map(|j| first[j])
                .min()
                .unwrap_or(len);
            first[i] = end - items[i].0.len();
        }
    }
    let mut stages: Vec<Vec<MOp>> = Vec::new();
    stages.resize_with(len, Vec::new);
    for (i, (segs, _, _)) in items.into_iter().enumerate() {
        for (k, sg) in segs.into_iter().enumerate() {
            stages[first[i] + k].extend(sg);
        }
    }
    let mut out: Vec<MOp> = Vec::with_capacity(slots.len());
    for (k, st) in stages.into_iter().enumerate() {
        if k > 0 {
            out.push(MOp::Barrier);
        }
        out.extend(st);
    }
    let head = out.len() + (head_from - cut);
    out.extend(slots.drain(cut..).map(|o| o.expect("a head op")));
    debug_assert!(slots.iter().all(|o| o.is_none() || matches!(o, Some(MOp::Barrier))));
    (out, head)
}

/// Whether prefill plans' MoE routers take `gemm_f32_r` (`OXINFER_PF_ROUTER=s`: `gemm_f32_s`; the
/// same results).
fn pf_router_r() -> bool {
    std::env::var("OXINFER_PF_ROUTER").map_or(true, |v| v != "s")
}

/// Whether prefill plans' routed experts take the pair GEMMs (`mmagp_*` / `mmagq_*`, the
/// activation in their stores; `OXINFER_PF_XPAIR=0`: the gate / up GEMMs and `silu_half`).
fn pf_xpair() -> bool {
    std::env::var("OXINFER_PF_XPAIR").map_or(true, |v| v != "0")
}

/// Whether prefill plans' dependences compare the columns of token rows (`OXINFER_PF_COLS=0`:
/// spans of the buffers).
fn pf_cols() -> bool {
    std::env::var("OXINFER_PF_COLS").map_or(true, |v| v != "0")
}

/// Whether multi-token decode plans place their barriers by columns as prefill plans do (see
/// `cols` in `build_plan_inner`; `OXINFER_DEC_COLS=0`: every view for all its token rows).
fn dec_cols() -> bool {
    std::env::var("OXINFER_DEC_COLS").map_or(true, |v| v != "0")
}

/// Multi-token decode plans: an attention's query, key and value matvecs (the Linears before a
/// QkRope, which read the same input and would share a stage), when K-quants, take a barrier
/// between them in steps of at least this many tokens (`OXINFER_DEC_KBAR=N`, 0: never).
fn dec_kbar() -> usize {
    // (Read as each plan is built.)
    std::env::var("OXINFER_DEC_KBAR").ok().and_then(|v| v.parse().ok()).unwrap_or(6)
}

/// Whether prefill plans fuse Gemma 4's MoE layer tails (`MOp::PfMoeTail`; `OXINFER_PF_MOE_TAIL=0`:
/// the combine, the two post norms and the residual step apart).
fn pf_moe_tail() -> bool {
    // (Read as each plan is built, so that `pf_ab` can compare.)
    std::env::var("OXINFER_PF_MOE_TAIL").map_or(true, |v| v != "0")
}

/// A Gemma 4 MoE layer's tail fused into one `MOp::PfMoeTail`: the graph ops of the routed
/// experts (`experts`), of the dense output's and the experts' post norms (`norms`, weights `wd`
/// and `we`, compiled to nothing) and the residual step with the next norm (`add_norm`); `eo` is
/// the experts' output view.
struct PfTail {
    experts: usize,
    norms: [usize; 2],
    add_norm: usize,
    eo: View,
    wd: Vec<f32>,
    we: Vec<f32>,
}

/// How a graph op touches buffer `b`: None not at all, Some(true) reading it (or unknown),
/// Some(false) writing it without reading.
fn pf_touch(op: &Op, b: usize) -> Option<bool> {
    let hit = |v: View| v.buf == b;
    match *op {
        Op::Linear { x, y, mode, .. } => {
            if hit(x) || hit(y) && !matches!(mode, LinMode::Store | LinMode::SiluPair | LinMode::GeluPair) {
                Some(true)
            } else {
                hit(y).then_some(false)
            }
        }
        Op::Norm { x, out, add, .. } => {
            if hit(x) || hit(out) && add {
                Some(true)
            } else {
                hit(out).then_some(false)
            }
        }
        Op::AddNorm { y, x, next, .. } => {
            if hit(y) || hit(x) {
                Some(true)
            } else {
                next.and_then(|(o, _)| hit(o).then_some(false))
            }
        }
        Op::QkRope { qkv, q_out, .. } => {
            if hit(qkv) {
                Some(true)
            } else {
                hit(q_out).then_some(false)
            }
        }
        Op::Attend { q, out, gate, .. } => {
            if hit(q) || gate.is_some_and(|(v, _)| hit(v)) {
                Some(true)
            } else {
                hit(out).then_some(false)
            }
        }
        Op::Route { x, logits, sel, .. } => {
            if hit(x) {
                Some(true)
            } else {
                (hit(logits) || hit(sel)).then_some(false)
            }
        }
        Op::Experts(ref ex) => {
            if hit(ex.x) || hit(ex.sel) || hit(ex.y) && ex.add {
                Some(true)
            } else {
                (hit(ex.y) || hit(ex.act)).then_some(false)
            }
        }
        Op::Glu { g, u, out, .. } => {
            if hit(g) || hit(u) {
                Some(true)
            } else {
                hit(out).then_some(false)
            }
        }
        _ => Some(true),
    }
}

/// Gemma 4's MoE layer tails in a prefill graph: routed experts writing `eo`, then `ob +=
/// norm(eo) we` and the residual step `AddNorm { y: ob, next }` whose next norm feeds a GEMM, with
/// `ob = norm(ob) wd` among the few routing ops before the experts, the same `eps` everywhere,
/// and neither `ob` nor `eo` read again before something overwrites them (so the tail stores
/// neither).
fn pf_moe_tails(g: &Graph) -> Vec<PfTail> {
    let mut v = Vec::new();
    let ops = &g.ops;
    let host: Vec<usize> = std::iter::once(g.hidden.buf)
        .chain(g.logits.map(|l| l.0.buf))
        .chain(g.capture.map(|c| c.0.buf))
        .chain(g.input2.map(|c| c.0.buf))
        .collect();
    // Not read before being overwritten (and not by the host).
    let dead = |from: usize, b: usize| !host.contains(&b) && ops[from..].iter().find_map(|op| pf_touch(op, b)).is_none_or(|r| !r);
    for (i, op) in ops.iter().enumerate() {
        let Op::Experts(ex) = op else { continue };
        if ex.add || ex.edits.is_some() || ex.lora.is_some() {
            continue;
        }
        let h = ex.h;
        let norm = |j: usize, x: View, out: View, add: bool| match ops.get(j) {
            Some(Op::Norm {
                x: nx,
                out: no,
                w: Some(w),
                pre,
                n,
                rows: 1,
                add: na,
                eps,
                ..
            }) if *nx == x && *no == out && *pre == 1.0 && *n == h && *na == add => Some((w.to_vec(), *eps)),
            _ => None,
        };
        let Some(Op::Norm { out: ob, .. }) = ops.get(i + 1) else { continue };
        let ob = *ob;
        let Some((we, e1)) = norm(i + 1, ex.y, ob, true) else { continue };
        let Some(Op::AddNorm {
            y,
            next: Some((hn, _)),
            n,
            eps: e2,
            ..
        }) = ops.get(i + 2)
        else {
            continue;
        };
        if *y != ob || *n != h || *e2 != e1 || !h.is_multiple_of(4) || h > PF_TAIL_MAX || ob.buf == ex.y.buf {
            continue;
        }
        if !matches!(ops.get(i + 3), Some(Op::Linear { x: lx, n_in, .. }) if lx == hn && *n_in == h) {
            continue;
        }
        // The dense output's norm, with only norms of other rows and the routing in between.
        let Some(j) = (i.saturating_sub(6)..i).rev().find(|&j| norm(j, ob, ob, false).is_some()) else {
            continue;
        };
        let (wd, e0) = norm(j, ob, ob, false).unwrap();
        let between_ok = ops[j + 1..i].iter().all(|op| match *op {
            Op::Norm { x, out, .. } => x.buf != ob.buf && out.buf != ob.buf && out.buf != ex.y.buf,
            Op::Route { x, .. } => x.buf != ob.buf,
            _ => false,
        });
        if e0 != e1 || !between_ok || !dead(i + 3, ob.buf) || !dead(i + 3, ex.y.buf) {
            continue;
        }
        v.push(PfTail {
            experts: i,
            norms: [j, i + 1],
            add_norm: i + 2,
            eo: ex.y,
            wd,
            we,
        });
    }
    v
}

/// Whether prefill plans' fused AddNorms also make the plain norms of the new residual that
/// follow (`pf_norm_absorb`; `OXINFER_PF_ABSORB=0`: separate norms).
fn pf_absorb() -> bool {
    // (Read as each plan is built, so that `pf_ab` can compare.)
    std::env::var("OXINFER_PF_ABSORB").map_or(true, |v| v != "0")
}

/// One-token plans: for each AddNorm, the one-row RMSNorm right before it that adds into its y
/// (Gemma 4 26B-A4B: the routed experts' post norm, `ob += norm(eo) w`), which the AddNorm's
/// kernel then computes first (`dec_norm_add_norm`, the same arithmetic on the same threads): a
/// dispatch and a barrier fewer per MoE layer (`OXINFER_DEC_NORM_PRE=0`: the separate norm).
fn dec_norm_pre(g: &Graph) -> Vec<Option<usize>> {
    let mut pre = vec![None; g.ops.len()];
    for (i, w) in g.ops.windows(2).enumerate() {
        if let [
            Op::Norm {
                out,
                w: Some(_),
                pre: p,
                n,
                rows: 1,
                add: true,
                ..
            },
            Op::AddNorm { y, n: n2, .. },
        ] = w
            && *p == 1.0
            && y == out
            && n == n2
            && i + 1 < g.head_from
        {
            pre[i + 1] = Some(i);
        }
    }
    pre
}

/// Decode plans (one-token and exact multi-token): the GLUs (`Op::Glu` in place on a lone
/// matvec's output, the matvec right before it) that the matvec's stores take
/// (`MvMode::GeluMul` / `SiluMul`, `dec_glu`'s arithmetic): a dispatch and a barrier fewer
/// (Gemma 4 E2B / E4B: the per-layer embeddings' gates). `OXINFER_DEC_GLU_MV=0`: the separate
/// GLU.
fn dec_glu_after(g: &Graph) -> Vec<bool> {
    let mut v = vec![false; g.ops.len()];
    if std::env::var("OXINFER_DEC_GLU_MV").is_ok_and(|x| x == "0") {
        return v;
    }
    for (i, w) in g.ops.windows(2).enumerate() {
        if let [
            Op::Linear {
                w2: None,
                n_out,
                y,
                mode: LinMode::Store,
                ..
            },
            Op::Glu { g: gg, u, out, n, .. },
        ] = w
            && gg == y
            && out == y
            && n == n_out
            && u.buf != y.buf
            && i + 1 < g.head_from
        {
            v[i + 1] = true;
        }
    }
    v
}

/// Decode plans: an AddNorm without a next norm followed by the norm of its x into another
/// view (Muse Glimmer: its post norms have an eps of their own, so the graph splits the fused
/// residual step) as one `dec_add_norm`, the norm's eps carried in `AN::has_next`: one dispatch
/// and one barrier fewer a residual step. Marks the norms taken. `OXINFER_DEC_NORM_AFTER=0`: the
/// two ops.
fn dec_norm_after(g: &Graph) -> Vec<bool> {
    let mut v = vec![false; g.ops.len()];
    if std::env::var("OXINFER_DEC_NORM_AFTER").is_ok_and(|x| x == "0") {
        return v;
    }
    for (i, w) in g.ops.windows(2).enumerate() {
        if let [
            Op::AddNorm { x, next: None, n, .. },
            Op::Norm {
                x: nx,
                out,
                w: Some(nw),
                pre,
                n: n2,
                rows: 1,
                add: false,
                eps: e2,
                ..
            },
        ] = w
            && nx == x
            && out.buf != x.buf
            && n == n2
            && nw.len() == *n
            && *pre == 1.0
            && i + 1 != g.head_from
            && e2.to_bits() > 1
            && *e2 > 0.0
        {
            v[i + 1] = true;
        }
    }
    v
}

/// Decode plans (one-token and multi-token): Qwen4-Exp's hyper-connection
/// reads (`Ew::SiluScale(1 / hc)` of the down
/// projection's outputs in place, the up projection of them, `Op::HcPre` of its outputs) as one
/// kernel, `mvh_<fmt>_<L>` (L = 32 / hc lanes a row, the up projection's rows of at most L
/// chunks): two dispatches and two barriers fewer a read, the results within an ulp or two of the
/// three ops'. Marks the SiLU (1) and the two ops it takes (2). `OXINFER_DEC_HC_UP=0`: the three
/// ops.
fn dec_hc_up(g: &Graph) -> Vec<u8> {
    let mut v = vec![0u8; g.ops.len()];
    if std::env::var("OXINFER_DEC_HC_UP").is_ok_and(|x| x == "0") {
        return v;
    }
    for (i, w) in g.ops.windows(3).enumerate() {
        use crate::gpu::decode::Ew;
        if let [
            Op::Ew {
                kind: Ew::SiluScale(sc),
                a,
                b: None,
                out,
                n: lr,
            },
            Op::Linear {
                w: uw,
                dev,
                w2: None,
                n_out,
                n_in,
                x,
                y,
                mode: LinMode::Store,
            },
            Op::HcPre {
                gate, out: hout, n, hc, ..
            },
        ] = w
            && a == out
            && x == a
            && n_in == lr
            && gate == y
            && n_out == &(n * hc)
            && [2, 4, 8, 16].contains(hc)
            && *sc == 1.0 / *hc as f32
            && hout.buf != y.buf
            && !crate::gpu::decode::is_streamed(dev)
            && i + 2 < g.head_from
            && let Some(fmt) = MvFmt::of(uw)
            && fmt.mvh()
            && n_in.is_multiple_of(fmt.chunk())
            && n_in / fmt.chunk() <= 32 / hc
        {
            v[i] = 1;
            v[i + 1] = 2;
            v[i + 2] = 2;
        }
    }
    v
}

/// Qwen4-Exp's hyper-connection write in prefill and decoding
/// (`Op::HcPost`) and the per-stream RMSNorms of the next read right after it (one norm of each
/// of the `hc` streams it wrote, in order, weights of one row each, no pre-scale) as one kernel,
/// `dec_hc_post_norm` (a threadgroup a stream: the write's arithmetic, then `dec_rms_norm`'s on
/// the values it wrote): a dispatch and a barrier fewer a write. Marks the write (1) and the norms
/// it takes (2). `OXINFER_DEC_HC_POST=0`: the separate ops.
fn dec_hc_post_norm(g: &Graph) -> Vec<u8> {
    let mut v = vec![0u8; g.ops.len()];
    if std::env::var("OXINFER_DEC_HC_POST").is_ok_and(|x| x == "0") {
        return v;
    }
    for (i, op) in g.ops.iter().enumerate() {
        let Op::HcPost { x, n, hc, .. } = *op else { continue };
        if i + hc >= g.head_from || n > 8 * 1024 {
            continue;
        }
        let mut eps0 = None;
        let mut out0 = None;
        let ok = (0..hc).all(|s| match &g.ops[i + 1 + s] {
            Op::Norm {
                x: nx,
                out,
                w: Some(w),
                pre,
                n: nn,
                rows: 1,
                add: false,
                eps,
                ..
            } => {
                let e0 = *eps0.get_or_insert(*eps);
                let o0 = *out0.get_or_insert(*out);
                *nx == x.at(s * n) && *out == o0.at(s * n) && out.buf != x.buf && *nn == n && w.len() == n && *pre == 1.0 && e0 == *eps
            }
            _ => false,
        });
        if ok {
            v[i] = 1;
            v[i + 1..i + 1 + hc].fill(2);
        }
    }
    v
}

/// `dec_topk` / `pf_topk`'s mode (`p.z`): 0 softmax, 1 softmax times the per-expert scales, 2
/// sigmoid routing; plus 4: the softmax over all the logits (not renormalized over the k).
fn topk_mode(sigmoid: bool, scale: bool, all: bool) -> u32 {
    (if sigmoid { 2 } else { scale as u32 }) | (all as u32) << 2
}

/// `dec_moe_fuse`'s marks: a Route whose top k the experts' pair kernel takes (the Route emits its
/// matvec alone), the Experts that take it.
const MOE_ROUTE: u8 = 1;
/// The shared expert's down projection run beside the pair kernel (`MOp::Experts::side`): on that
/// Linear and on the Experts.
const MOE_SIDE: u8 = 2;
/// With [`MOE_SIDE`], experts that stored their sum: the down rows store theirs (raw, `Store`) and
/// the experts' sums add after them (`Add`, or `SumAddGated` for a gated shared expert).
const MOE_STORE: u8 = 4;

/// Decode plans (one-token and exact multi-token, `mt`: each token's experts with the one-token
/// kernels, the rows of a batched step get their one-token steps' bits): a MoE block
/// (`Op::Route`, a shared expert's gate / up pair and its down projection into the routed
/// experts' `y`, `Op::Experts`) in three stages instead of five: the
/// router's matvec with the shared pair, the routed pairs (taking the top k: `_pairr` / `_pairsr`)
/// with the shared down rows, the routed sums. The marks of each op and the order to compile the
/// ops in (the shared pair before the experts). The same bits: `dec_topk`'s picks and weights, the
/// matvecs' sums, added into `y` in the same order; where the experts stored and the shared expert
/// added, the shared expert's raw rows go into `y` first and the sums do AddGated's arithmetic
/// on them (`MvMode::SumAddGated`: a fused multiply-add here, so a gated value stored first and
/// added second would round otherwise). `OXINFER_DEC_MOE_FUSE=0`: the separate stages (`route`
/// / `side`: one of the two).
fn dec_moe_fuse(g: &Graph, mt: bool) -> (Vec<u8>, Vec<usize>) {
    let n = g.ops.len();
    let mut m = vec![0u8; n];
    let mut order: Vec<usize> = (0..n).collect();
    let only = std::env::var("OXINFER_DEC_MOE_FUSE").unwrap_or_default();
    if only == "0" || g.gate.is_some() {
        return (m, order);
    }
    let (route_on, side_on) = (only != "side", only != "route");
    let end = g.head_from.min(n);
    for i in 0..end {
        let Op::Route {
            x,
            n_exp,
            k,
            logits,
            sel,
            expert_scale: None,
            sigmoid: None,
            // (`route_slot` renormalizes over the k.)
            renorm: true,
            ..
        } = g.ops[i]
        else {
            continue;
        };
        if n_exp > 256 || k == 0 || k > 32 {
            continue;
        }
        let Some(j) = (i + 1..(i + 4).min(end)).find(|&j| matches!(&g.ops[j], Op::Experts(ex) if ex.sel == sel)) else {
            continue;
        };
        let Op::Experts(ex) = &g.ops[j] else { continue };
        if ex.edits.is_some() || ex.lora.is_some() || ex.x != x || ex.relu2 {
            continue;
        }
        // Only matvecs in between, leaving the selection and the logits alone.
        let lin_ok = |o: &Op| matches!(*o, Op::Linear { x: lx, y, .. } if lx.buf != sel.buf && y.buf != sel.buf && y.buf != logits.buf);
        if !g.ops[i + 1..j].iter().all(lin_ok) {
            continue;
        }
        if route_on {
            m[i] |= MOE_ROUTE;
            m[j] |= MOE_ROUTE;
        }
        // The shared expert: its pair p on the experts' input, its down projection d into their y.
        let pair_out = |p: usize| match g.ops.get(p) {
            Some(&Op::Linear {
                w2: Some(_),
                x: px,
                y: a,
                mode: LinMode::SiluPair | LinMode::GeluPair,
                ..
            }) if px == x && ![ex.act.buf, sel.buf, logits.buf, ex.y.buf, x.buf].contains(&a.buf) => Some(a),
            _ => None,
        };
        let down_ok = |d: usize, a: View| match g.ops.get(d) {
            Some(&Op::Linear {
                w2: None,
                x: dx,
                y: dy,
                mode,
                ..
            }) => {
                let gate_ok = match mode {
                    LinMode::AddGated(v) => ![ex.y.buf, ex.act.buf, sel.buf].contains(&v.buf),
                    LinMode::Add => true,
                    _ => false,
                };
                gate_ok && dx == a && dy == ex.y && ![x.buf, ex.act.buf, sel.buf, logits.buf, a.buf].contains(&ex.y.buf)
            }
            _ => false,
        };
        // (pair, down, whether the experts stored: the down rows then store)
        let shared = if j == i + 3 && ex.add {
            // Route, pair, down (adding), experts adding: the down rows still add first.
            Some((i + 1, i + 2, false))
        } else if j == i + 1 && !ex.add {
            // Route, experts storing, pair, down adding.
            Some((i + 2, i + 3, true))
        } else if j == i + 2 && !ex.add {
            Some((i + 1, i + 3, true))
        } else {
            None
        };
        let Some((p, d, store)) = shared.filter(|_| side_on) else {
            continue;
        };
        if d >= end || !pair_out(p).is_some_and(|a| down_ok(d, a)) {
            continue;
        }
        m[d] |= MOE_SIDE | if store { MOE_STORE } else { 0 };
        m[j] |= MOE_SIDE | if store { MOE_STORE } else { 0 };
        // Route, pair, experts, down.
        // (Multi-token plans: the shared pair's one dispatch for all the tokens first, then the
        // router's dispatch a token: M3 Ultra, Qwen4-35B-A3B, 8 rows ~0.3 ms a step less GPU
        // time than the other way round; one-token plans the same either way.)
        if mt {
            order[i..=i + 3].copy_from_slice(&[p, i, j, d]);
        } else {
            order[i..=i + 3].copy_from_slice(&[i, p, j, d]);
        }
    }
    (m, order)
}

/// Norms a prefill plan's fused AddNorms make too (`MOp::AddNormHalf::ex`): for each AddNorm that
/// takes `pf_add_norm_half` (its next norm feeding the next op's GEMM), up to two later RMSNorms of
/// its new residual `x` (one row, no add, no pre-scale, the same `n` and `eps`) with only GEMMs,
/// GLUs and norms of other rows in between, none of which writes `x` or touches the norm's output
/// (Gemma 4 26B-A4B: the router's input and the experts'). Their sums run in the AddNorm's order,
/// not `dec_rms_norm`'s.
fn pf_norm_absorb(g: &Graph) -> Vec<(usize, Vec<usize>)> {
    let ops = &g.ops;
    let mut v = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let Op::AddNorm {
            x,
            next: Some((o, _)),
            n,
            eps,
            ..
        } = *op
        else {
            continue;
        };
        if !n.is_multiple_of(4)
            || n > PF_NORM_MAX
            || !matches!(ops.get(i + 1), Some(Op::Linear { x: lx, n_in, .. }) if *lx == o && *n_in == n)
        {
            continue;
        }
        let mut found = Vec::new();
        // Buffers the ops in between must leave alone (the residual and the norms' outputs).
        let mut keep = vec![x.buf];
        for (j, op) in ops.iter().enumerate().skip(i + 1) {
            if found.len() == 2 {
                break;
            }
            match *op {
                Op::Norm {
                    x: nx,
                    out,
                    pre,
                    n: nn,
                    rows: 1,
                    add: false,
                    eps: ne,
                    ..
                } if nx == x && pre == 1.0 && nn == n && ne == eps && out.buf != x.buf && !keep.contains(&out.buf) => {
                    found.push(j);
                    keep.push(out.buf);
                }
                Op::Linear { x: lx, y, .. } if !keep.contains(&lx.buf) && !keep.contains(&y.buf) => {}
                Op::Glu { g: gg, u, out, .. } if !keep.contains(&gg.buf) && !keep.contains(&u.buf) && !keep.contains(&out.buf) => {}
                Op::Norm { x: nx, out, .. } if !keep.contains(&nx.buf) && !keep.contains(&out.buf) => {}
                _ => break,
            }
        }
        if !found.is_empty() {
            v.push((i, found));
        }
    }
    v
}

/// [`pf_schedule`] places the ops with slack as late as their dependents allow (default), or as
/// early as their dependences allow (`OXINFER_PF_REORDER=early`).
fn pf_late() -> bool {
    std::env::var("OXINFER_PF_REORDER").map_or(true, |v| v != "early")
}

/// Whether prefill plans make the GEMMs' half rows in the SwiGLU / GeGLU before them
/// (`pf_glu_half`, the same values; `OXINFER_PF_GLU_HALF=0`: a separate `x_half`).
fn pf_glu_half() -> bool {
    // (Read as each plan is built, so that `pf_ab` can compare.)
    std::env::var("OXINFER_PF_GLU_HALF").map_or(true, |v| v != "0")
}
/// Whether prefill plans run a gate / up pair and its SwiGLU as one GEMM (`mmap_*`, the same
/// values); `OXINFER_PF_PAIR=0`: two GEMMs and `pf_glu_half`. Read as each plan is built.
fn pf_pair() -> bool {
    std::env::var("OXINFER_PF_PAIR").map_or(true, |v| v != "0")
}
/// Whether prefill plans make the GEMMs' half rows in the RMSNorm before them (`pf_norm_half`,
/// which sums in another order than `dec_rms_norm`; `OXINFER_PF_NORM_HALF=0`: `dec_rms_norm`
/// and a separate `x_half`).
fn pf_norm_half() -> bool {
    // (Read as each plan is built, so that `pf_ab` can compare.)
    std::env::var("OXINFER_PF_NORM_HALF").map_or(true, |v| v != "0")
}
/// Widest rows `pf_glu_half` and `pf_norm_half` take (`PF_GLU_V` and `PF_NORM_V` in the shader).
const PF_GLU_MAX: usize = 256 * 64;
const PF_NORM_MAX: usize = 256 * 4 * 8;
/// Range ids of the half key / value slots of `pfm_*` (one per slot from here).
const PF_KVH_RES: usize = PF_RES + 16;
/// Positions before a chunk that `pfm_*`'s half rows hold beyond the chunk's own (a later chunk
/// starting further on attends with `pff_*`).
const PF_KVH_PAST: usize = 6144;
/// Rows per threadgroup of the fast verification matmuls (`FV_R` in the shader).
const FV_ROWS: usize = 32;
/// The formats with fast matmuls (a chunk loader `fv_load8` in the shader); other formats keep the
/// exact multi-token kernels in fast plans.
const FV_FORMATS: [MvFmt; 9] = [
    MvFmt::Bf16,
    MvFmt::Q8,
    MvFmt::Q4,
    MvFmt::Gguf(GgmlType::F16),
    MvFmt::Gguf(GgmlType::Q4_0),
    MvFmt::Gguf(GgmlType::Q8_0),
    MvFmt::Gguf(GgmlType::Q4_K),
    MvFmt::Gguf(GgmlType::Q5_K),
    MvFmt::Gguf(GgmlType::Q6_K),
];

/// Fast plans on M3-class GPUs ([`crate::metal::GpuClass::M3`]): the token count from which a
/// matvec of `n_out` rows takes the fast kernel instead of the exact ones (`usize::MAX`: never;
/// None: other GPUs, the fast kernel always). The fast kernel's threadgroups take 32 rows each, so
/// short outputs leave most of an 80-core GPU idle, and at 2 tokens the exact kernels are as fast
/// or faster (`decode_mvk_bench`, M3 Ultra, Q8_0, 4 tokens: 256 x 8192 54 -> 12 us, 4 x 8192 59
/// -> 8, 512 x 2048 16 -> 8; 2 tokens: 2048 x 4096 32 -> 19, 8192 x 2048 33 -> 29). From 4096
/// rows the fast kernel from 3 tokens on, from 2048 rows from 6 (2048 x 4096 at 4 tokens: Q4_K 50
/// -> 36 us, Q6_K 49 -> 31), below 2048 rows never. `OXINFER_FV_FROM=a,b` sets the token counts
/// (`a` from 4096 rows, `b` from 2048).
fn fv_m3_from(n_out: usize) -> Option<usize> {
    if crate::metal::gpu_class() != crate::metal::GpuClass::M3 {
        return None;
    }
    static B: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    let &(wide, mid) = B.get_or_init(|| {
        let v: Vec<usize> = std::env::var("OXINFER_FV_FROM")
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_default();
        (v.first().copied().unwrap_or(3).max(1), v.get(1).copied().unwrap_or(6).max(1))
    });
    Some(match n_out {
        4096.. => wide,
        2048.. => mid,
        _ => usize::MAX,
    })
}

/// The fast verification matmul of a format (affine: oxinfer Q4 with MLX offsets) for up to `tt`
/// tokens (one of [`MVK_TOKENS`]), its rows' blocks split over `ksg` SIMD-groups (one of
/// [`FV_KSG`]).
fn fv_name(f: MvFmt, affine: bool, tt: usize, ksg: usize) -> String {
    let k = if ksg == 4 { String::new() } else { format!("_k{ksg}") };
    format!("fv_{}{}_{tt}{k}", f.name(), if affine { "a" } else { "" })
}

/// SIMD-groups splitting a fast verification matmul's rows (`KSG` in the shader).
const FV_KSG: [usize; 2] = [4, 8];

/// Whether the partial sums of `ksg` SIMD-groups for `tt` tokens fit in threadgroup memory.
fn fv_ksg_fits(ksg: usize, tt: usize) -> bool {
    ksg * 2 * tt * FV_ROWS * 4 <= 32768
}

/// The SIMD-groups splitting each row of a fast verification matmul of `n_out` rows for up to
/// `tt` tokens: on M3-class GPUs 8 below [`FV_KSG_ROWS`] rows, whose threadgroups of 32 rows
/// are few for the GPU (`decode_mvk_bench`, M3 Ultra, Q4_K at 8 tokens, 4 / 8 SIMD-groups:
/// Muse Glimmer's 6656 x 19968 down projections 294.6 / 252.8 us, 4096 x 6656 92.6 / 63.5,
/// 6656 x 4096 57.6 / 51.7; its 19968 x 6656 pairs 444.1 / 434.7, so they keep 4; 16
/// SIMD-groups were slower), else 4. The kernels of 8 and of 16 tokens split a row alike, so
/// that a token's row has the same bits whatever pass it is in
/// (`decode_fv_rows_do_not_depend_on_the_pass`; 16 tokens on 4 SIMD-groups were faster: Muse
/// Glimmer's verification of 10 to 15 rows 77-80 ms against 80-83). `OXINFER_FV_KSG=n` sets it
/// where it fits.
fn fv_ksg(n_out: usize, tt: usize) -> usize {
    static OVER: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let over = *OVER.get_or_init(|| {
        std::env::var("OXINFER_FV_KSG")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|k| FV_KSG.contains(k))
    });
    let m3 = crate::metal::gpu_class() == crate::metal::GpuClass::M3;
    let k = over.unwrap_or(if m3 && n_out < FV_KSG_ROWS { 8 } else { 4 });
    if fv_ksg_fits(k, tt) { k } else { 4 }
}

/// See [`fv_ksg`].
const FV_KSG_ROWS: usize = 16384;

/// Whether a fast plan's matvec verifies up to 8 rows on the exact SIMD-group matrix kernels
/// ([`MvkKind::Mma`]) rather than the fast matmul: Q4_K rows whose length is not a multiple of
/// 4096 values, where those are faster (`OXINFER_FV_MMA=0`: never). Measured on an M3 Ultra,
/// us at 8 tokens, the fast matmul / the exact kernels: Muse Glimmer's 19968 x 6656 pairs 441.1
/// / 416.9, 6656 x 19968 252.0 / 224.0, 4096 x 6656 63.5 / 64.6, 6656 x 4096 51.6 / 52.0, and
/// its GGUF with its drafter (256 tokens, three runs) 72.6-75.5 tok/s against 77.2-77.7 so (the
/// same reply); Qwen3-8B's 4096 x 4096 37.4 / 40.2, 4096 x 12288 103.2 / 109.7, the 12288 x 4096
/// pairs 149.0 / 154.2 keep the fast matmul, and so does oxinfer Q4 (the INT4 folder with its
/// drafter 76.6-76.9 tok/s against 69.6-69.8).
fn fv_mma(fmt: MvFmt, n_out: usize, n_in: usize, ks: usize, pair: bool) -> bool {
    fmt == MvFmt::Gguf(GgmlType::Q4_K)
        && !n_in.is_multiple_of(4096)
        && mma_ok()
        && mvk_variant(fmt, n_out, n_in, ks, 8, pair).1 == MvkKind::Mma
        && std::env::var("OXINFER_FV_MMA").map_or(true, |v| v != "0")
}

/// Whether fast plans use the fast matmuls (`OXINFER_FAST_KERNELS=0` keeps the exact multi-token
/// kernels in them, for measurements).
fn fast_kernels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXINFER_FAST_KERNELS").is_none_or(|v| v != "0"))
}

/// Parameters of a matvec (`MV` in the shader).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MvParams {
    pub n_out: u32,
    pub n_in: u32,
    pub mode: u32,
    pub rows_per_tg: u32,
    pub w_off: u64,
    pub s_off: u64,
    pub w2_off: u64,
    pub s2_off: u64,
    pub o_off: u64,
    pub o2_off: u64,
    pub gpr: u32,
    pub gk: u32,
    pub ldy: u32,
    pub _p: u32,
}

/// The geometries of the expert kernels on tiled copies (`mvxt_<fmt>_<rows>x<groups>`): rows a
/// threadgroup (a lane a row, 32 / rows lanes each) and SIMD-groups a threadgroup.
/// (Gemma 4 26B-A4B Q4_0, `dec_ab`: the pair kernel at 16 x 8 or 8 x 8 and the sum at 16 x 4
/// decode as fast as the checkpoint's layout on `mvx_*`; 16 x 2: -2%, 32 x 4: -4%, 32 x 1: -24%.)
pub(crate) const XT_GEOS: [(usize, usize); 4] = [(16, 4), (16, 8), (8, 8), (32, 4)];

/// The geometry of the tiled expert kernels of `part` ("pair" or "sum"):
/// `OXINFER_XT_GEO_PAIR` / `_SUM` or `OXINFER_XT_GEO` (`<rows>x<groups>`), else 16 x 8 for the
/// pairs, 16 x 4 for the sums.
fn xt_geo(part: &str) -> (usize, usize) {
    let parse = |k: &str| {
        let v = std::env::var(k).ok()?;
        let (r, g) = v.split_once('x')?;
        Some((r.parse().ok()?, g.parse().ok()?)).filter(|g| XT_GEOS.contains(g))
    };
    parse(&format!("OXINFER_XT_GEO_{}", part.to_uppercase()))
        .or_else(|| parse("OXINFER_XT_GEO"))
        .unwrap_or(if part == "pair" { (16, 8) } else { (16, 4) })
}

/// The expert kernel of `fmt` (`part`: "pair", "sum" or "bsum") for weights of row parameters
/// `q` (`expert_tables`): on tiled copies (`GG_TILED` in the row bytes) `mvxt_<fmt>_<geo>` of the
/// geometry `geo` (rows, SIMD-groups), else `mvx_<fmt>` (a row a threadgroup of 32 threads).
fn xname(fmt: MvFmt, q: (u32, u32), part: &str, geo: (usize, usize)) -> String {
    if q.0 & super::GG_TILED != 0 {
        format!("mvxt_{}_{}x{}_{part}", fmt.name(), geo.0, geo.1)
    } else {
        format!("mvx_{}_{part}", fmt.name())
    }
}

/// Whether multi-token plans run every token's expert sums in one dispatch of the `_bsum`
/// kernels (`OXINFER_XB=0`: a dispatch per token, the same results).
fn xb_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_XB").map_or(true, |v| v != "0"))
}

/// The down projections in Qwen4's UD-Q4_K_M and GSQ-RCO IQ2_S files (32 values a lane).
fn short_sum_format(fmt: MvFmt) -> bool {
    use GgmlType::*;
    matches!(fmt, MvFmt::Gguf(Q4_K | Q5_K | Q6_K | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S))
}

/// The threads a threadgroup of the split gate / up pair kernel (`mvx_<fmt>_pairs`: a
/// SIMD-group per round of 32 chunks, `_pair`'s results) for rows of `n_in` inputs: rows of 2
/// to 4 rounds, on M3-class GPUs (where it was measured); None elsewhere (`mvx_<fmt>_pair`).
fn split_pair_threads(fmt: MvFmt, n_in: usize) -> Option<usize> {
    let rounds = pair_rounds(fmt, n_in);
    ((2..=4).contains(&rounds) && crate::metal::gpu_class() == crate::metal::GpuClass::M3).then_some(32 * rounds)
}

/// The rounds of 32 chunks of a row of `n_in` inputs of `fmt` (a lane's chunks in the expert
/// kernels).
fn pair_rounds(fmt: MvFmt, n_in: usize) -> usize {
    (n_in / fmt.kernel_types().2).div_ceil(32)
}

/// The formats with routed-expert kernels of their own (`mvxd_<fmt>_pair` / `_sum`, DeepSeek
/// V4.1's experts) and their rows a threadgroup: (pair, sum).
fn mvxd_rows(f: MvFmt) -> Option<(usize, usize)> {
    match f {
        MvFmt::Gguf(GgmlType::IQ1_S | GgmlType::IQ1_M) => Some((2, 2)),
        MvFmt::Gguf(GgmlType::IQ2_XXS | GgmlType::IQ2_S) => Some((1, 2)),
        MvFmt::Gguf(GgmlType::MXFP4) => Some(MXFP4_ROWS),
        _ => None,
    }
}

/// Rows a SIMD-group of `mvxd_MXFP4_pair` / `_sum`.
const MXFP4_ROWS: (usize, usize) = (2, 2);

/// `mxfp4_h`: for a byte of an MXFP4 block, its two E2M1 values (ggml's doubled table) as halves,
/// the low nibble's in the low 16 bits (the `mvxd_MXFP4` kernels' dots).
pub(crate) fn mxfp4_half_pairs() -> String {
    let h = |n: usize| half::f16::from_f32(crate::ggml::tables::KVALUES_MXFP4[n] as f32).to_bits() as u32;
    let mut s = String::from("constant uint mxfp4_h[256] = {");
    for b in 0..256usize {
        let _ = write!(s, "{}{:#x}", if b > 0 { "," } else { "" }, h(b & 15) | (h(b >> 4) << 16));
    }
    s.push_str("};\n");
    s
}

/// `iq1s_grid_h`: the IQ1_S / IQ1_M grid (`IQ1S_GRID`, ternary signed bytes) as halves, 8 to a
/// 16-byte row (the `mvxd_` kernels' IQ1 dots).
fn iq1s_half_grid() -> String {
    let mut s = String::from("constant uint4 iq1s_grid_h[2048] = {");
    for (i, &g) in crate::ggml::tables::IQ1S_GRID.iter().enumerate() {
        let h = |b: usize| -> u32 {
            match (g >> (8 * b)) as u8 {
                0 => 0,
                1 => 0x3c00,
                _ => 0xbc00,
            }
        };
        let w: Vec<String> = (0..4).map(|k| format!("{:#x}", h(2 * k) | (h(2 * k + 1) << 16))).collect();
        let _ = write!(s, "{}uint4({})", if i > 0 { "," } else { "" }, w.join(","));
    }
    s.push_str("};\n");
    s
}

impl MetalBackend {
    /// An expert kernel for one token (`sum`: the down projection's, else the gate / up pair's)
    /// and its rows a threadgroup of 32 threads: `mvxd_<fmt>` where the format has one, else
    /// `mvx_<fmt>` (one row). The pair runs over (n_out / rows, k) threadgroups, the sum over
    /// (n_out / rows, 1).
    pub(crate) fn expert_pipe(&self, fmt: MvFmt, sum: bool) -> Option<(Id, usize)> {
        let part = if sum { "sum" } else { "pair" };
        match mvxd_rows(fmt) {
            Some((nrp, nrs)) => Some((
                self.named_pipeline(&format!("mvxd_{}_{part}", fmt.name()))?,
                if sum { nrs } else { nrp },
            )),
            None => Some((self.named_pipeline(&format!("mvx_{}_{part}", fmt.name()))?, 1)),
        }
    }
}

/// A weight matrix as the matvec kernels address it.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct MvWeight {
    pub fmt: MvFmt,
    pub n_out: usize,
    pub n_in: usize,
    pub data: Id,
    pub data_off: u64,
    pub scales: Id,
    pub scales_off: u64,
    pub offs: Id,
    pub offs_off: u64,
    /// Row bytes (raw formats) or offset groups per row (affine Q4).
    pub gpr: u32,
    /// Affine Q4: blocks per offset group (0: not affine).
    pub gk: u32,
}

impl MvWeight {
    pub(crate) fn new(w: &WeightRef, dev: &DeviceWeight, n_out: usize, n_in: usize) -> Option<Self> {
        let mw = dev.downcast_ref::<MetalWeight>()?;
        Self::of_format(MvFmt::of(w)?, w, mw, n_out, n_in)
    }

    /// [`Self::new`] for a plan's matvecs and the few-rows products: NVFP4 blocks too
    /// ([`MvFmt::of_dense`]; the tensor's factor is the float at `scales_off`).
    pub(crate) fn dense(w: &WeightRef, dev: &DeviceWeight, n_out: usize, n_in: usize) -> Option<Self> {
        let mw = dev.downcast_ref::<MetalWeight>()?;
        let fmt = MvFmt::of_dense(w, n_in)?;
        if fmt == MvFmt::Gguf(GgmlType::NVFP4) && mw.scales.is_none() {
            return None;
        }
        Self::of_format(fmt, w, mw, n_out, n_in)
    }

    fn of_format(fmt: MvFmt, w: &WeightRef, mw: &MetalWeight, n_out: usize, n_in: usize) -> Option<Self> {
        if !n_in.is_multiple_of(fmt.chunk()) || (matches!(fmt, MvFmt::Gguf(_)) && !n_in.is_multiple_of(32)) {
            return None;
        }
        let (gpr, gk) = match w {
            WeightRef::Gguf(g) => (g.row_bytes() as u32, 0),
            WeightRef::Bf16(_) => ((n_in * 2) as u32, 0),
            _ => match &mw.offsets {
                Some((_, gpr, gk)) => (*gpr, *gk),
                None => (0, 0),
            },
        };
        let (offs, offs_off) = match &mw.offsets {
            Some((b, _, _)) => (b.id, b.offset_bytes as u64),
            None => (mw.data.id, 0),
        };
        Some(MvWeight {
            fmt,
            n_out,
            n_in,
            data: mw.data.id,
            data_off: mw.data.offset_bytes as u64,
            scales: mw.scales.as_ref().map_or(mw.data.id, |s| s.id),
            scales_off: mw.scales.as_ref().map_or(0, |s| s.offset_bytes as u64),
            offs,
            offs_off,
            gpr,
            gk,
        })
    }
}

impl MvWeight {
    /// A streamed weight (`crate::gpu::decode::StreamedWeight`): no buffers yet (the plan wraps
    /// the unit's memory per step, see [`MvWeight::bind`]); returns the addresses of the data,
    /// scales and affine offsets (0 when absent).
    fn streamed(w: &WeightRef, n_out: usize, n_in: usize) -> Option<(Self, [usize; 3])> {
        let fmt = MvFmt::of(w)?;
        if !n_in.is_multiple_of(fmt.chunk()) || (matches!(fmt, MvFmt::Gguf(_)) && !n_in.is_multiple_of(32)) {
            return None;
        }
        let at = |p: *const u8| p as usize;
        let (gpr, gk, addr) = match w {
            WeightRef::Gguf(g) => {
                if g.block_scales.is_some() {
                    return None; // FP8 block scales: not on the decode kernels
                }
                (g.row_bytes() as u32, 0, [at(g.data.as_ptr()), 0, 0])
            }
            WeightRef::Bf16(v) => ((n_in * 2) as u32, 0, [at(v.as_ptr() as *const u8), 0, 0]),
            WeightRef::Q8(m) => (0, 0, [at(m.q.as_ptr() as *const u8), at(m.scales.as_ptr() as *const u8), 0]),
            WeightRef::Q4(m) => {
                let (gpr, gk, o) = match &m.offsets {
                    Some(o) => ((n_in / o.group) as u32, (o.group / 32) as u32, at(o.v.as_ptr() as *const u8)),
                    None => (0, 0, 0),
                };
                (gpr, gk, [at(m.q.as_ptr()), at(m.scales.as_ptr() as *const u8), o])
            }
        };
        let null = std::ptr::null_mut();
        Some((
            MvWeight {
                fmt,
                n_out,
                n_in,
                data: null,
                data_off: 0,
                scales: null,
                scales_off: 0,
                offs: null,
                offs_off: 0,
                gpr,
                gk,
            },
            addr,
        ))
    }

    /// Points a streamed weight at its memory inside `bufs`: `(span start, span end, buffer,
    /// buffer offset of the span start)`. False when an address lies in none of them.
    fn bind(&mut self, addr: &[usize; 3], bufs: &[(usize, usize, Id, usize)]) -> bool {
        let find = |a: usize| bufs.iter().find(|b| a >= b.0 && a < b.1).map(|b| (b.2, (a - b.0 + b.3) as u64));
        let Some((d, doff)) = find(addr[0]) else { return false };
        (self.data, self.data_off) = (d, doff);
        (self.scales, self.scales_off) = if addr[1] != 0 {
            match find(addr[1]) {
                Some(v) => v,
                None => return false,
            }
        } else {
            (d, 0)
        };
        (self.offs, self.offs_off) = if addr[2] != 0 {
            match find(addr[2]) {
                Some(v) => v,
                None => return false,
            }
        } else {
            (d, 0)
        };
        true
    }
}

/// A matvec of a plan whose weights stream (see `Graph::units`): its op index and the addresses
/// of its weight (and the pair's second weight).
struct StreamedMv {
    mop: usize,
    w: [usize; 3],
    w2: Option<[usize; 3]>,
}

/// Per expert, per projection (gate or fused gate/up, up, down): the addresses of its data,
/// scales and affine offsets (0: none).
type ExpertAddrs = [[usize; 3]; 3];

/// The routed experts of a plan that stream (on-demand parts of their unit): the op, the unit,
/// the address tables the op reads (filled per step), each expert's memory, and where the op
/// finds the chosen experts (`k` ids per token, `sel_stride` bytes apart).
struct StreamedExperts {
    mop: usize,
    unit: usize,
    tabs: [Id; 3],
    addrs: Vec<ExpertAddrs>,
    sel: usize,
    sel_stride: usize,
    k: usize,
}

/// A streaming unit of a plan: where its ops start, the streamer's unit, and for a unit that is
/// not resident the memory to wrap per step.
struct PlanUnit {
    start: usize,
    unit: usize,
    spans: Option<Vec<(usize, usize)>>,
}

/// Matvec output modes (`MV::mode`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MvMode {
    Store = 0,
    Add = 1,
    SiluPair = 2,
    GeluPair = 3,
    AddGated = 4,
    /// The experts' pair kernels with LoRA updates: the raw gate and up outputs (`2 n_out` per
    /// slot), the activation taken after the updates (`xlora_act`).
    RawPair = 5,
    /// DeepSeek's clamped SwiGLU pair: `silu(min(a, l)) * clamp(b, -l, l)`, the limit `l` at
    /// the gate buffer (the expert pair kernels: after the k ids and weights of the selection).
    SiluClampPair = 6,
    /// A matvec and the GLU after it (`dec_glu`'s arithmetic on the row's value),
    /// `gelu(Wx) * u` / `silu(Wx) * u`, u at the gate buffer (see [`dec_glu_after`]).
    GeluMul = 7,
    SiluMul = 8,
    /// `relu(Wx)^2` (Nemotron-H; the expert pair kernels: of the first matrix).
    Relu2 = 9,
    /// Mistral 5's clamped squared ReLU, `(l tanh(relu(Wx) / l))^2`, the clamp `l` at the gate
    /// buffer (one for every token).
    SqTanhClamp = 10,
    /// The routed experts' sums (`_sum`, `_sum16`) after a gated shared expert's raw down rows
    /// stored in y beside their pair kernel (`MOp::Experts::side`): `y = sum + y / (1 +
    /// exp(-g))`, AddGated's arithmetic, `g` at `MvParams::_p` floats from the selection.
    SumAddGated = 11,
}

impl MetalBackend {
    /// The matvec pipeline for a format and variant.
    pub(crate) fn mv_pipe(&self, fmt: MvFmt, nr: usize, ks: usize) -> Option<Id> {
        if nr >= 8 {
            // The short-row kernels (`mv_short`).
            return (ks == MVS_KS && fmt.specialized())
                .then(|| self.named_pipeline(&format!("mvs_{}_{}", fmt.name(), MVS_KS * 32 / nr)))?;
        }
        if !fmt.specialized() && (nr, ks) != (2, 4) {
            return None;
        }
        self.named_pipeline(&format!("mv_{}_{nr}_{ks}", fmt.name()))
    }

    /// The few-rows matvec pipeline for a format and a row length: one output row per
    /// threadgroup, with enough SIMD-groups to cover the row's chunks in one or two passes (GGUF
    /// formats take chunks of 32 values, one dequantized block of their GEMM loader).
    pub(crate) fn mvt_pipe(&self, fmt: MvFmt, n_in: usize) -> Option<(Id, usize, usize)> {
        let chunk = if matches!(fmt, MvFmt::Gguf(_)) { 32 } else { fmt.chunk() };
        let ks = (n_in / chunk / 64).clamp(1, 4).next_power_of_two().min(4);
        Some((self.named_pipeline(&format!("mvt_{}_1_{ks}", fmt.name()))?, 1, ks))
    }
    /// The multi-token matvec pipeline for up to `tt` tokens (one of [`MVK_CLASSES`]).
    pub(crate) fn mvk_pipe(&self, fmt: MvFmt, nr: usize, ks: usize, tt: usize, kind: MvkKind, g: MvkGeo) -> Option<Id> {
        if !fmt.specialized() && ks != 4 {
            return None;
        }
        self.named_pipeline(&fmt.mvk_name(nr, ks, tt, kind, g))
    }
    /// The multi-token matvec kernels of a format and SIMD-group split for steps of up to `tokens`
    /// tokens: the kernel of every token class that holds such a step.
    pub(crate) fn mvk_pipes(&self, fmt: MvFmt, n_out: usize, n_in: usize, ks: usize, tokens: usize, pair: bool) -> Option<MvkPipe> {
        let mut pipes = [(std::ptr::null_mut(), 0, 0); MVK_CLASSES.len()];
        let top = mvk_class(tokens);
        for (i, &tt) in MVK_CLASSES.iter().enumerate() {
            let tt = if i <= top { tt } else { MVK_CLASSES[top] };
            // Qwen4's 2048-wide rows have 64 chunks. Groups 2 and 3 of
            // the one-token kernel add only zeros, so dropping them preserves
            // its reduction. On an M3 Ultra at 8 tokens the Q8_0 8192 x 2048
            // matvec falls from 138 to 95 us and the Q5_K 248320 x 2048 head
            // from 3388 to 2249 us on two half rows (at 2 tokens keep four
            // groups and one float row, 749 us against 1019). On wide
            // Q8_0 projections at 16 tokens, two groups still help the
            // matrix kernel (8192 x 2048, 59.6 to 50.7 us).
            let two = match fmt {
                MvFmt::Gguf(GgmlType::Q8_0) => (4096..MVK_TALL).contains(&n_out) && tt >= 2,
                MvFmt::Gguf(GgmlType::Q5_K) => n_out >= MVK_TALL && (3..=8).contains(&tt),
                _ => false,
            };
            let ks = if ks == 4 && n_in == 2048 && !pair && two && crate::metal::gpu_class() == crate::metal::GpuClass::M3 {
                2
            } else {
                ks
            };
            let (mut nr, mut kind, mut g) = mvk_variant(fmt, n_out, n_in, ks, tt, pair);
            // The same two idle groups for IQ4_XS. Drop them only on
            // the matrix kernels so vector fallbacks keep their tuning.
            let groups = if kind == MvkKind::Mma && fmt == MvFmt::Gguf(GgmlType::IQ4_XS) && ks == 4 && n_in == 2048 {
                2
            } else {
                ks
            };
            let mut pipe = self.mvk_pipe(fmt, nr, groups, tt, kind, g)?;
            if kind == MvkKind::Mma {
                // Eight rows per threadgroup, KS SIMD-groups per matrix.
                // Pairs and short projections can need more than 128 threads.
                let threads = 32 * groups * (1 + pair as usize) * g.g;
                if self.guard.limit(pipe) >= threads {
                    pipes[i] = (pipe, 8, threads);
                    continue;
                }
                (nr, kind, g) = mvk_variant_with(fmt, n_out, n_in, ks, tt, pair, false);
                if kind == MvkKind::Mma {
                    return None;
                }
                pipe = self.mvk_pipe(fmt, nr, ks, tt, kind, g)?;
            }
            // The larger groups of NVFP4 pairs need 512 threads. The same kernel with
            // one row group (also compiled for few rows) takes 128 on a smaller device.
            if g.g > 1 && self.guard.limit(pipe) < 32 * ks * g.g {
                g.g = 1;
                pipe = self.mvk_pipe(fmt, nr, ks, tt, kind, g)?;
            }
            pipes[i] = (pipe, nr * g.g, 32 * ks * g.g);
        }
        Some(MvkPipe::Exact(pipes))
    }
}

/// The index in [`MVK_CLASSES`] of the smallest token class holding `t` tokens (the largest
/// beyond them).
pub(crate) fn mvk_class(t: usize) -> usize {
    MVK_CLASSES.iter().position(|&c| c >= t).unwrap_or(MVK_CLASSES.len() - 1)
}

/// The kernels of a matvec in a multi-token plan: the exact ones by token class (pipeline and rows
/// per threadgroup) and the threads per threadgroup, or one fast kernel (pipeline, rows,
/// threads).
#[derive(Clone, Copy)]
pub(crate) enum MvkPipe {
    Exact([(Id, usize, usize); MVK_CLASSES.len()]),
    Fast(Id, usize, usize),
    /// The exact kernels below `from` tokens (at most [`MVK_MIXED`] + 1: those of the first token
    /// classes), the fast one from there on (see [`fv_m3_from`]).
    Mixed([(Id, usize, usize); MVK_MIXED], (Id, usize, usize), usize),
}

/// Exact kernels an `MvkPipe::Mixed` holds (of 1 to 8 tokens: no larger than `Exact`).
pub(crate) const MVK_MIXED: usize = 8;

impl MvkPipe {
    /// The pipeline, rows per threadgroup and threads per threadgroup for a step of `t` tokens.
    pub(crate) fn pick(&self, t: usize) -> (Id, usize, usize) {
        match *self {
            MvkPipe::Exact(p) => p[mvk_class(t)],
            MvkPipe::Fast(pipe, nr, threads) => (pipe, nr, threads),
            MvkPipe::Mixed(p, fast, from) => {
                if t >= from {
                    fast
                } else {
                    p[mvk_class(t)]
                }
            }
        }
    }
}

/// Parameters of a multi-token matvec (`MVK` in the shader): the token count and the x, y and
/// gate strides in floats.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MvkParams {
    m: MvParams,
    ntok: u32,
    sx: u32,
    sy: u32,
    sgate: u32,
}

/// `objc_msgSend` typed for the encoder calls, and their selectors, looked up once (`Objc::msg_send`
/// and `Objc::sel` go through `dlsym`, too slow for the ~1000 calls of a decode step).
pub(crate) struct Fns {
    pub(crate) guard: super::guard::Guard,
    set_buf: MsgSetBuffer,
    set_bytes: MsgSetBytes,
    barrier: unsafe extern "C" fn(Id, Sel, u64),
    use_res: unsafe extern "C" fn(Id, Sel, *const Id, usize, usize),
    pub(crate) enc_type: unsafe extern "C" fn(Id, Sel, u64) -> Id,
    pub(crate) msg0: Msg0,
    pub(crate) void: MsgVoid,
    pub(crate) status: MsgU,
    contents: MsgPtr,
    s_buf: Sel,
    s_bytes: Sel,
    s_barrier: Sel,
    s_use_res: Sel,
    pub(crate) s_enc_type: Sel,
    pub(crate) s_cb: Sel,
    pub(crate) s_end: Sel,
    pub(crate) s_commit: Sel,
    pub(crate) s_wait: Sel,
    pub(crate) s_status: Sel,
    s_contents: Sel,
    pub(crate) s_release: Sel,
}

impl Fns {
    pub(crate) fn new(b: &MetalBackend) -> Self {
        let o = &b.o;
        Fns {
            guard: b.guard,
            set_buf: o.msg_send(),
            set_bytes: o.msg_send(),
            barrier: o.msg_send(),
            use_res: o.msg_send(),
            enc_type: o.msg_send(),
            msg0: o.msg_send(),
            void: o.msg_send(),
            status: o.msg_send(),
            contents: o.msg_send(),
            s_buf: b.sels.set_buffer,
            s_bytes: b.sels.set_bytes,
            s_barrier: o.sel(c"memoryBarrierWithScope:"),
            s_use_res: b.sels.use_resources,
            s_enc_type: o.sel(c"computeCommandEncoderWithDispatchType:"),
            s_cb: b.sels.command_buffer,
            s_end: b.sels.end_encoding,
            s_commit: b.sels.commit,
            s_wait: b.sels.wait,
            s_status: b.sels.status,
            s_contents: b.sels.contents,
            s_release: b.sels.release,
        }
    }
    pub(crate) fn contents(&self, b: Id) -> *mut u8 {
        unsafe { (self.contents)(b, self.s_contents) as *mut u8 }
    }
}

/// A compute encoder being filled through [`Fns`]. Its pipelines and dispatches go through
/// the [`super::guard::Guard`], which holds every dispatch to what its pipeline takes on this
/// device.
pub(crate) struct FastEnc<'f> {
    pub enc: Id,
    pub f: &'f Fns,
}

impl<'f> FastEnc<'f> {
    pub(crate) fn new(enc: Id, f: &'f Fns) -> Self {
        FastEnc { enc, f }
    }
}

impl FastEnc<'_> {
    pub(crate) fn pipe(&self, p: Id) {
        self.f.guard.pipe(self.enc, p);
    }
    pub(crate) fn buf(&self, b: Id, offset: usize, index: usize) {
        unsafe { (self.f.set_buf)(self.enc, self.f.s_buf, b, offset, index) };
    }
    pub(crate) fn bytes<T>(&self, v: &T, index: usize) {
        unsafe {
            (self.f.set_bytes)(
                self.enc,
                self.f.s_bytes,
                v as *const T as *const c_void,
                std::mem::size_of::<T>(),
                index,
            )
        };
    }
    pub(crate) fn bytes_slice(&self, v: &[f32], index: usize) {
        unsafe {
            (self.f.set_bytes)(
                self.enc,
                self.f.s_bytes,
                v.as_ptr() as *const c_void,
                std::mem::size_of_val(v),
                index,
            )
        };
    }
    /// The threads a threadgroup for the pipeline set last, for a kernel that works with any
    /// multiple of `unit` up to `want`: `want` where the device takes it of this pipeline,
    /// else the largest multiple of `unit` it takes ([`super::guard::fit`]).
    pub(crate) fn fit(&self, want: usize, unit: usize) -> usize {
        super::guard::fit(want, unit, self.f.guard.current(self.enc))
    }
    /// Dispatches a kernel that takes its element from the thread's position in the grid
    /// over `n` elements by `rows`: threadgroups of `want` threads, or of what the pipeline
    /// takes where that is less (such a kernel computes the same with any).
    pub(crate) fn dispatch_flat(&self, n: usize, rows: usize, want: usize) {
        let t = self.fit(want, 32);
        self.dispatch((n.div_ceil(t), rows), t);
    }
    /// [`Self::fit`] among `want` halved down to `unit` (kernels that share a fixed count of
    /// elements out: `want` is `unit` times a power of two).
    pub(crate) fn fit_pow2(&self, want: usize, unit: usize) -> usize {
        super::guard::fit_pow2(want, unit, self.f.guard.current(self.enc))
    }
    pub(crate) fn dispatch(&self, groups: (usize, usize), threads: usize) {
        self.f.guard.dispatch(self.enc, (groups.0, groups.1, 1), threads);
    }
    /// [`Self::dispatch`] over a 3-D grid of threadgroups.
    pub(crate) fn dispatch3(&self, groups: (usize, usize, usize), threads: usize) {
        self.f.guard.dispatch(self.enc, groups, threads);
    }
    /// [`Self::dispatch`] with the threadgroup counts read by the GPU from `buf` at `offset`
    /// (three u32s, written by an earlier dispatch).
    pub(crate) fn dispatch_indirect(&self, buf: Id, offset: usize, threads: usize) {
        self.f.guard.dispatch_indirect(self.enc, buf, offset, threads);
    }
    /// Makes buffers reached only through addresses resident for this encoder.
    pub(crate) fn use_resources(&self, ids: &[Id]) {
        if !ids.is_empty() {
            unsafe { (self.f.use_res)(self.enc, self.f.s_use_res, ids.as_ptr(), ids.len(), 1) };
        }
    }
    /// Makes the writes of earlier dispatches visible to later ones (concurrent encoders).
    pub(crate) fn barrier(&self) {
        unsafe { (self.f.barrier)(self.enc, self.f.s_barrier, 1) }; // MTLBarrierScopeBuffers
    }
}

/// A command buffer with a concurrent compute encoder on it, for a profile that times its parts
/// one by one ([`end_timed`]).
pub(crate) fn begin_enc(b: &MetalBackend, f: &Fns) -> (Id, Id) {
    unsafe {
        let cb = (f.msg0)(b.queue, f.s_cb);
        (cb, (f.enc_type)(cb, f.s_enc_type, 1))
    }
}

/// Ends the encoder `enc` of [`begin_enc`], commits `cb` and waits for it: its GPU seconds.
pub(crate) fn end_timed(b: &MetalBackend, f: &Fns, cb: Id, enc: Id) -> f64 {
    end_commit(f, cb, enc);
    wait_timed(b, f, cb)
}

/// Ends the encoder `enc` of [`begin_enc`] and commits `cb`.
pub(crate) fn end_commit(f: &Fns, cb: Id, enc: Id) {
    unsafe {
        (f.void)(enc, f.s_end);
        (f.void)(cb, f.s_commit);
    }
}

/// Waits for a committed command buffer: its GPU seconds.
pub(crate) fn wait_timed(b: &MetalBackend, f: &Fns, cb: Id) -> f64 {
    unsafe {
        (f.void)(cb, f.s_wait);
        let time: unsafe extern "C" fn(Id, Sel) -> f64 = b.o.msg_send();
        time(cb, b.o.sel(c"GPUEndTime")) - time(cb, b.o.sel(c"GPUStartTime"))
    }
}

/// The kind of a plan op, for the GPU time profiles (`OXINFER_PF_PROFILE`).
fn op_kind(op: &MOp) -> String {
    match op {
        MOp::Gemm { n_out, n_in, .. } => format!("gemm {n_out}x{n_in}"),
        MOp::GemmF32 { n_out, n_in, .. } => format!("gemm f32 {n_out}x{n_in}"),
        MOp::Mv { w, w2, t, .. } => format!(
            "mv {}x{}{}{}",
            w.n_out,
            w.n_in,
            if w2.is_some() { " pair" } else { "" },
            if t.is_none() { " each" } else { "" }
        ),
        MOp::Experts { .. } => "experts".into(),
        MOp::Topk { .. } => "topk".into(),
        MOp::GdnRule { .. } => "delta rule".into(),
        MOp::Attn { .. } => "attn".into(),
        MOp::XHalf { .. } => "xhalf".into(),
        MOp::Norm { .. } => "norm".into(),
        MOp::HcPostNorm { .. } => "hc write+norm".into(),
        MOp::Ew { .. } => "ew".into(),
        MOp::Glu { .. } => "glu".into(),
        MOp::Fold { .. } => "fold".into(),
        MOp::AddRows { .. } => "addrows".into(),
        MOp::PfTopk { .. } => "topk".into(),
        MOp::PfExperts(_, ph) => match *ph {
            0 => "experts route".into(),
            1 => "experts gather".into(),
            2 => "experts gate/up".into(),
            3 => "experts act".into(),
            4 => "experts down".into(),
            5 => "experts combine".into(),
            _ => "experts".into(),
        },
        MOp::PfGdn { .. } => "gdn rule".into(),
        MOp::GdnConv { .. } => "conv".into(),
        MOp::Mamba2 { .. } => "mamba2".into(),
        MOp::PfAttn { .. } => "attn".into(),
        MOp::PfFlash { .. } => "flash attn".into(),
        MOp::PfKvHalf { .. } => "kv half".into(),
        MOp::NormHalf { .. } => "norm+half".into(),
        MOp::AddNormHalf { .. } => "addnorm+half".into(),
        MOp::PfMoeTail { .. } => "moe tail".into(),
        MOp::GluHalf { .. } => "glu+half".into(),
        MOp::QkRope { .. } => "qkrope".into(),
        MOp::QsaKey { .. } => "qsa key".into(),
        MOp::QsaScore { .. } => "qsa score".into(),
        MOp::QsaTopk { .. } => "qsa topk".into(),
        MOp::PleGate { .. } => "ple".into(),
        MOp::LoopBlend { .. } => "loop".into(),
        _ => "other".into(),
    }
}

/// `OXINFER_PF_PROFILE` is set: prefill plans run each op in a command buffer of its own and
/// add up the GPU time per kind of op ([`pf_report`]; slower, for profiling).
fn pf_prof() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXINFER_PF_PROFILE").is_some())
}
static PF_TIMES: std::sync::Mutex<Vec<(String, f64, usize)>> = std::sync::Mutex::new(Vec::new());
fn pf_note(kind: String, g: f64) {
    let mut v = PF_TIMES.lock().unwrap();
    match v.iter_mut().find(|x| x.0 == kind) {
        Some(x) => {
            x.1 += g;
            x.2 += 1;
        }
        None => v.push((kind, g, 1)),
    }
}
/// Clears the times of [`pf_report`].
pub(crate) fn pf_reset() {
    PF_TIMES.lock().unwrap().clear();
}
/// Prints the GPU time per kind of op of the prefill plan steps so far (`OXINFER_PF_PROFILE`).
pub(crate) fn pf_report() {
    let v = PF_TIMES.lock().unwrap();
    let tot: f64 = v.iter().map(|x| x.1).sum();
    for x in v.iter() {
        eprintln!("  {:<24} {:8.1} ms {:6} ops", x.0, x.1 * 1e3, x.2);
    }
    eprintln!("  total {:.1} ms", tot * 1e3);
}

/// `OXINFER_DEC_PROFILE=N`: decode plans (not prefill ones) run each op in a command buffer of
/// its own, add up the GPU time and the weight bytes per kind of op, and print them every N
/// steps (slower, for profiling: the ops of a step no longer overlap).
fn dec_prof() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("OXINFER_DEC_PROFILE")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
    })
}
/// Bytes of a matvec's weight (its codes and scales).
fn mv_bytes(w: &MvWeight) -> usize {
    match w.fmt {
        MvFmt::Bf16 => w.n_out * w.n_in * 2,
        MvFmt::Q8 => w.n_out * w.n_in + w.n_out * w.n_in / 32 * 4,
        MvFmt::Q4 => w.n_out * w.n_in / 2 + w.n_out * w.n_in / 32 * 2,
        MvFmt::Gguf(k) => w.n_out * k.row_bytes(w.n_in),
    }
}
/// [`op_kind`] with the matvecs' format, and the bytes of weights the op reads.
fn dec_kind(op: &MOp) -> (String, usize) {
    match op {
        MOp::Mv { w, w2, .. } => (
            format!("{} {}", op_kind(op), w.fmt.name()),
            mv_bytes(w) + w2.as_ref().map_or(0, mv_bytes),
        ),
        MOp::Attn { window, gate, .. } => (
            format!(
                "attn{}{}",
                if window.is_some() { " sliding" } else { " global" },
                if gate.is_some() { " gated" } else { "" }
            ),
            0,
        ),
        _ => (op_kind(op), 0),
    }
}
/// Steps, then (kind, GPU seconds, ops, bytes) of [`dec_prof`].
#[allow(clippy::type_complexity)]
static DEC_TIMES: std::sync::Mutex<(usize, Vec<(String, f64, usize, usize)>)> = std::sync::Mutex::new((0, Vec::new()));
fn dec_note(kind: String, g: f64, bytes: usize) {
    let mut v = DEC_TIMES.lock().unwrap();
    match v.1.iter_mut().find(|x| x.0 == kind) {
        Some(x) => {
            x.1 += g;
            x.2 += 1;
            x.3 += bytes;
        }
        None => v.1.push((kind, g, 1, bytes)),
    }
}
/// Counts a profiled step; every [`dec_prof`] steps prints the times per step and clears them.
fn dec_step_done(t: usize, every: usize) {
    let mut v = DEC_TIMES.lock().unwrap();
    v.0 += 1;
    if v.0 < every {
        return;
    }
    let n = v.0 as f64;
    let tot: f64 = v.1.iter().map(|x| x.1).sum();
    let bytes: usize = v.1.iter().map(|x| x.3).sum();
    eprintln!("[decode steps of {t} tokens, op by op, per step over {} steps:]", v.0);
    v.1.sort_by(|a, b| b.1.total_cmp(&a.1));
    for x in v.1.iter() {
        let gbs = if x.3 > 0 {
            format!("{:6.0} GB/s", x.3 as f64 / x.1 / 1e9)
        } else {
            String::new()
        };
        eprintln!("  {:<34} {:8.3} ms {:6.1} ops {gbs}", x.0, x.1 / n * 1e3, x.2 as f64 / n);
    }
    eprintln!(
        "  total {:.3} ms, {:.2} GB of weights, {:.0} GB/s",
        tot / n * 1e3,
        bytes as f64 / n / 1e9,
        bytes as f64 / tot / 1e9
    );
    *v = (0, Vec::new());
}

/// Prefill GEMMs on GPUs without matrix units: those with at most this many outputs may split
/// their K range when their tiles are fewer than [`PF_SMALL_TILES`] (`MOp::Gemm::split`).
const PF_SPLIT_MAX_OUT: usize = 1024;
/// Threadgroups a split GEMM aims at (80-core M3 Ultra: 256 x 8192 at 512 tokens, 64 tiles,
/// in 5 parts).
const PF_SPLIT_TGS: usize = 320;
/// Floats of one GEMM's split parts: at most (`PF_SPLIT_TGS` + tiles) tiles of 64 x 32.
const PF_SPLIT_FLOATS: usize = 2 * PF_SPLIT_TGS * 64 * 32;
/// `OXINFER_PF_SPLITK=0` turns the split-K prefill GEMMs off (comparisons).
fn pf_split_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_PF_SPLITK").map_or(true, |v| v != "0"))
}
/// The parts of a split-K prefill GEMM of `t` tokens (1: no split): enough to fill about
/// [`PF_SPLIT_TGS`] threadgroups, at least 256 inputs each, and the K range of each part.
fn pf_split(n_out: usize, n_in: usize, t: usize) -> (usize, usize) {
    let tiles = (n_out / 64) * t.div_ceil(super::MMA_TM_S);
    if tiles >= PF_SMALL_TILES {
        return (1, n_in);
    }
    let s = PF_SPLIT_TGS.div_ceil(tiles).min(n_in / 256).max(1);
    let kc = (n_in / super::MMA_KB).div_ceil(s) * super::MMA_KB;
    (n_in.div_ceil(kc), kc)
}

/// Lanes per state column of the prefill Gated DeltaNet recurrence (`OXINFER_PF_GDN_LANES` 4, 8
/// or 16; default 4 on GPUs with matrix units, as tuned on the M5 Max, and 16 without: M3 Ultra,
/// Qwen4-35B-A3B's 30 layers at 512 tokens 27.4 -> 14.7 ms, 8 lanes 16.9).
fn pf_gdn_lanes(units: bool) -> usize {
    static L: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    L.get_or_init(|| match std::env::var("OXINFER_PF_GDN_LANES").ok().and_then(|v| v.parse().ok()) {
        Some(l @ (4 | 8 | 16)) => Some(l),
        _ => None,
    })
    .unwrap_or(if units { 4 } else { 16 })
}

/// Widest rows of `pf_moe_tail` (256 threads x PF_TAIL_V float4s).
const PF_TAIL_MAX: usize = 256 * 4 * 4;
/// Prefill GEMMs with fewer 128-row tiles than this take 32-row ones (measured on an M5 Max).
const PF_SMALL_TILES: usize = 160;
/// Command buffers of a prefill pass (without MoE layers): each layer's new keys and values are
/// copied to the host caches once the part that wrote them has completed.
const PF_PARTS: usize = 8;
/// Prefill GEMMs: a last partial 128- or 64-row tile of at most this many rows takes 32-row
/// tiles.
const PF_REM_ROWS: usize = 64;
/// u32s of the device MoE routing's indirect dispatch sizes (`pf_route`'s `args`).
const PF_ROUTE_ARGS: usize = 21;
/// `MOp::PfExperts`: every phase in one op.
const PF_X_ALL: u8 = u8::MAX;
/// Rows of the prefill GEMMs' middle tiles (`MOp::Gemm::pipes[2]`).
const PF_TM_M: usize = 64;
/// Multi-token plans: bytes of QSA block score rows (see `MOp::QsaScore`).
const QSA_SCORE_BYTES: usize = 32 << 20;

/// `OXINFER_METAL_TRACE` is set.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXINFER_METAL_TRACE").is_some())
}

static HOST_TICK: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
/// Nanoseconds per `mach_absolute_time` tick.
fn host_tick_ns() -> f64 {
    #[repr(C)]
    struct Tb {
        numer: u32,
        denom: u32,
    }
    unsafe extern "C" {
        fn mach_timebase_info(tb: *mut Tb) -> i32;
    }
    let mut tb = Tb { numer: 1, denom: 1 };
    // SAFETY: writes the two fields.
    unsafe { mach_timebase_info(&mut tb) };
    tb.numer as f64 / tb.denom.max(1) as f64
}

/// Runs `encode` over the ranges of `parts`, one command buffer each with a concurrent compute
/// encoder, committed as soon as it is encoded (the GPU starts on the first while the rest is
/// encoded), and waits for the last; returns whether all completed and the GPU time in seconds.
pub(crate) fn run_concurrent(
    b: &MetalBackend,
    f: &Fns,
    parts: &[std::ops::Range<usize>],
    encode: impl Fn(&FastEnc, std::ops::Range<usize>),
) -> (bool, f64) {
    run_concurrent_then(b, f, parts, encode, |_| {})
}

/// The command buffers to report as failed ([`inject_failures`]), and how many were counted.
static FAIL_AT: std::sync::Mutex<Option<Vec<usize>>> = std::sync::Mutex::new(None);
static FAIL_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Whether a step's hidden rows are read back wrong ([`inject_wrong`]): 0 unset, 1 on, 2 off.
static WRONG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests, and `OXINFER_METAL_FAIL_AT=N[,M...]`: the Nth, Mth... command buffers
/// [`run_concurrent`] waits for from now on (counted from 1) are reported as failed though they
/// ran, as a buffer the device gave up on part of the way (out of memory, a timeout) is: what
/// a failed pass leaves behind is then what the caller recovers from. Empty: none.
pub(crate) fn inject_failures(at: &[usize]) {
    *FAIL_AT.lock().unwrap_or_else(|e| e.into_inner()) = Some(at.to_vec());
    FAIL_N.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Tests, and `OXINFER_METAL_WRONG=1`: every pass's hidden states come back reversed and four
/// times too large, as a device that computes something else than the CPU gives them (what the load's
/// self-check, [`crate::devcheck`], is there to catch).
pub(crate) fn inject_wrong(on: bool) {
    WRONG.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn wrong_injected() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match WRONG.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => *ENV.get_or_init(|| std::env::var("OXINFER_METAL_WRONG").is_ok_and(|v| v == "1")),
    }
}

/// How many passes of language models the device ran in this process, by any of their paths
/// (a decode plan's steps, prompt passes, rows and chained passes; Inkling-2's engine; DeepSeek
/// V4.1's plan; a LookAtMyQuant pack's; the drafters'): [`crate::gpu::device_passes`]. A pass
/// over which it did not move was the host's.
static PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PASSES`].
pub(crate) fn passes() -> u64 {
    PASSES.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many command buffers of language models' passes were waited for since
/// [`inject_failures`] was last given a list that is not empty (the numbers it takes).
pub(crate) fn waits() -> usize {
    FAIL_N.load(std::sync::atomic::Ordering::Relaxed)
}

/// A pass of a language model ran on the device and gave `rows` (hidden states, logits,
/// features: whatever the host reads back of it): counted ([`passes`]), and made wrong when
/// asked ([`inject_wrong`]: reversed and four times too large, far from the right rows on any
/// model). Every path that reads a pass back calls it, so that one switch reaches them all.
pub(crate) fn pass_ran(rows: &mut [f32]) {
    PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    make_wrong(rows);
}

/// [`pass_ran`]'s second part alone, for what a pass gives back beside its first rows.
pub(crate) fn make_wrong(rows: &mut [f32]) {
    if wrong_injected() {
        rows.reverse();
        rows.iter_mut().for_each(|v| *v *= 4.0);
    }
}

/// [`pass_ran`] for a pass that chose its token on the device (a chained pass) among `vocab`:
/// the token as the host reads it.
pub(crate) fn pass_chose(tok: u32, vocab: usize) -> u32 {
    PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if wrong_injected() && vocab > 1 {
        // (Another token, whatever it was.)
        return ((tok as usize + vocab / 2 + 1) % vocab) as u32;
    }
    tok
}

/// Whether a command buffer the caller has waited for, of status `st`, completed: its status,
/// unless a failure is injected for it ([`fail_injected`]). A failure is said as
/// [`run_concurrent_then`] says it (for the loops that wait for their own buffers: the chained
/// passes).
pub(crate) fn waited(b: &MetalBackend, cb: Id, st: u64) -> bool {
    let st = if fail_injected() { 5 } else { st };
    if st != 4 {
        said_failed(b, cb, st);
    }
    st == 4
}

/// The degraded-mode warning of a command buffer `cb` that ended with status `st`, not
/// completed (4): never silent, with the system's reason.
fn said_failed(b: &MetalBackend, cb: Id, st: u64) {
    // SAFETY: `cb` is a command buffer the caller has waited for and still holds.
    let s = unsafe {
        let msg0: unsafe extern "C" fn(Id, Sel) -> Id = b.o.msg_send();
        let err = msg0(cb, b.o.sel(c"error"));
        if err.is_null() {
            "no error given".to_string()
        } else {
            b.o.nsstring_to_string(msg0(err, b.o.sel(c"localizedDescription")))
        }
    };
    if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
        eprintln!("[metal decode: command buffer status {st}: {s}]");
    }
    // Recorded once per reason (`GET /health`, the Status view): a device that fails its
    // command buffers (memory it could not wire, a timeout) keeps doing so.
    crate::gpu::warn(format!(
        "metal: the GPU failed a pass ({s}); such passes run again from the state before them, on the CPU where the \
         device's is lost, much slower (see docs/platforms.md, Metal failures)"
    ));
}

/// Whether the command buffer the caller has just waited for is to be reported as failed
/// though it ran ([`inject_failures`]): every wait of a language model's pass asks, in
/// [`run_concurrent_then`] or in its own loop (the chained passes'), so that the buffers are
/// counted in the order they are waited for.
pub(crate) fn fail_injected() -> bool {
    let mut at = FAIL_AT.lock().unwrap_or_else(|e| e.into_inner());
    let at = at.get_or_insert_with(|| {
        std::env::var("OXINFER_METAL_FAIL_AT")
            .map(|v| v.split(',').filter_map(|n| n.trim().parse().ok()).collect())
            .unwrap_or_default()
    });
    !at.is_empty() && at.contains(&(FAIL_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1))
}

/// [`run_concurrent`], calling `after(None)` once every part is committed and `after(Some(j))`
/// once part j has completed (host work overlapping the GPU's).
pub(crate) fn run_concurrent_then(
    b: &MetalBackend,
    f: &Fns,
    parts: &[std::ops::Range<usize>],
    encode: impl Fn(&FastEnc, std::ops::Range<usize>),
    after: impl FnMut(Option<usize>),
) -> (bool, f64) {
    let pool = Commands::new(b, f);
    let parts = parts.iter().map(|r| pool.encode(|e| encode(e, r.clone())));
    run_encoded_then(&pool, parts, after)
}

/// An autorelease pool scoped to a pass, including any command buffer
/// recorded on the CPU while the previous buffer executes.
pub(super) struct Commands<'a> {
    b: &'a MetalBackend,
    f: &'a Fns,
    pool: *mut std::ffi::c_void,
}

impl Drop for Commands<'_> {
    fn drop(&mut self) {
        // SAFETY: balanced with the push on this thread, including on unwind.
        unsafe { (self.b.sels.pool_pop)(self.pool) };
    }
}

/// A concurrent command buffer, ready to commit while its pool lives.
pub(super) struct Encoded<'p>(Id, std::marker::PhantomData<&'p ()>);

impl<'a> Commands<'a> {
    pub(super) fn new(b: &'a MetalBackend, f: &'a Fns) -> Self {
        let pool = unsafe { (b.sels.pool_push)() };
        Self { b, f, pool }
    }

    pub(super) fn encode(&self, encode: impl FnOnce(&FastEnc)) -> Encoded<'_> {
        let (cb, enc) = begin_enc(self.b, self.f);
        encode(&FastEnc::new(enc, self.f));
        unsafe { (self.f.void)(enc, self.f.s_end) };
        Encoded(cb, std::marker::PhantomData)
    }
}

/// The host can panic in an island or while encoding a later segment.
/// Drain committed work before unwinding releases the pass's arena.
struct Pending<'a> {
    f: &'a Fns,
    buffers: Vec<Id>,
    waited: usize,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        for &cb in &self.buffers[self.waited..] {
            // SAFETY: each committed buffer remains in the caller's pool.
            unsafe { (self.f.void)(cb, self.f.s_wait) };
        }
    }
}

/// Commit and wait in order. Each part may be encoded lazily, or have
/// been prepared during the preceding command buffer's execution.
pub(super) fn run_encoded_then<'p>(
    pool: &'p Commands<'_>,
    parts: impl ExactSizeIterator<Item = Encoded<'p>>,
    mut after: impl FnMut(Option<usize>),
) -> (bool, f64) {
    let (b, f) = (pool.b, pool.f);
    unsafe {
        let t0 = Instant::now();
        let mut pending = Pending {
            f,
            buffers: Vec::with_capacity(parts.len()),
            waited: 0,
        };
        let cbs = &mut pending.buffers;
        for Encoded(cb, _) in parts {
            (f.void)(cb, f.s_commit);
            cbs.push(cb);
        }
        let t1 = Instant::now();
        let ta = Instant::now();
        after(None);
        let mut t_after = ta.elapsed();
        let mut ok = true;
        for (j, &cb) in cbs.iter().enumerate() {
            (f.void)(cb, f.s_wait);
            pending.waited = j + 1;
            let st = match fail_injected() {
                true => 5, // MTLCommandBufferStatusError
                false => (f.status)(cb, f.s_status),
            };
            if st == 4 {
                let ta = Instant::now();
                after(Some(j));
                t_after += ta.elapsed();
            }
            if st != 4 {
                said_failed(b, cb, st);
            }
            ok &= st == 4;
        }
        let mut g = 0.0;
        if (pf_prof() || dec_prof().is_some()) && !cbs.is_empty() {
            let time: unsafe extern "C" fn(Id, Sel) -> f64 = b.o.msg_send();
            g = time(*cbs.last().unwrap(), b.o.sel(c"GPUEndTime")) - time(cbs[0], b.o.sel(c"GPUStartTime"));
        }
        if trace() && !cbs.is_empty() {
            let time: unsafe extern "C" fn(Id, Sel) -> f64 = b.o.msg_send();
            g = time(*cbs.last().unwrap(), b.o.sel(c"GPUEndTime")) - time(cbs[0], b.o.sel(c"GPUStartTime"));
            if std::env::var_os("OXINFER_METAL_TRACE_CBS").is_some() {
                let each: Vec<String> = cbs
                    .iter()
                    .map(|&cb| {
                        format!(
                            "{:.0}",
                            (time(cb, b.o.sel(c"GPUEndTime")) - time(cb, b.o.sel(c"GPUStartTime"))) * 1e6
                        )
                    })
                    .collect();
                eprintln!("[metal decode: command buffers' gpu us: {}]", each.join(" "));
            }
            let busy: f64 = cbs
                .iter()
                .map(|&cb| time(cb, b.o.sel(c"GPUEndTime")) - time(cb, b.o.sel(c"GPUStartTime")))
                .sum();
            // The host clock in the GPU timestamps' time base (mach_absolute_time, seconds).
            unsafe extern "C" {
                fn mach_absolute_time() -> u64;
            }
            let now = mach_absolute_time() as f64 * 1e-9 * HOST_TICK.get_or_init(host_tick_ns);
            eprintln!(
                "[metal decode: {} command buffers, encode {:.0} us, wait {:.0} us, gpu {:.0} us, busy {:.0} us, \
                 host work {:.0} us, first start {:.0} us after the first commit, done {:.0} us after the gpu]",
                cbs.len(),
                (t1 - t0).as_secs_f64() * 1e6,
                t1.elapsed().as_secs_f64() * 1e6,
                g * 1e6,
                busy * 1e6,
                t_after.as_secs_f64() * 1e6,
                (time(cbs[0], b.o.sel(c"GPUStartTime")) - (now - t0.elapsed().as_secs_f64())) * 1e6,
                (now - time(*cbs.last().unwrap(), b.o.sel(c"GPUEndTime"))) * 1e6,
            );
        }
        (ok, g)
    }
}

/// Encodes one matvec: `y = W x` (or the `mode` variants; `w2` is the up projection of a pair).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mv(
    e: &FastEnc,
    pipe: Id,
    nr: usize,
    ks: usize,
    w: &MvWeight,
    w2: Option<&MvWeight>,
    x: (Id, usize),
    y: (Id, usize),
    mode: MvMode,
    gate: (Id, usize),
) {
    let w2 = w2.unwrap_or(w);
    let p = MvParams {
        n_out: w.n_out as u32,
        n_in: w.n_in as u32,
        mode: mode as u32,
        rows_per_tg: nr as u32,
        w_off: w.data_off,
        s_off: w.scales_off,
        w2_off: w2.data_off,
        s2_off: w2.scales_off,
        o_off: w.offs_off,
        o2_off: w2.offs_off,
        gpr: w.gpr,
        gk: w.gk,
        ldy: 0,
        _p: 0,
    };
    e.pipe(pipe);
    e.buf(w.data, 0, 0);
    e.buf(w.scales, 0, 1);
    e.buf(x.0, x.1, 2);
    e.buf(y.0, y.1, 3);
    e.bytes(&p, 4);
    e.buf(w2.data, 0, 5);
    e.buf(w2.scales, 0, 6);
    e.buf(w.offs, 0, 7);
    e.buf(w2.offs, 0, 8);
    e.buf(gate.0, gate.1, 9);
    e.dispatch((w.n_out.div_ceil(nr), 1), 32 * ks);
}

/// Run a plan's matvec over all its tokens. On M3, split Qwen4's
/// larger Q5_K projections into two balanced groups of up to eight
/// so each takes its own specialized kernel. The 16-token kernel
/// uses sweeps of four. At 12 and 16 tokens the 248320 x 2048
/// head costs 2 x 1709 and 2 x 2250 us, down from 6323 and 8620
/// (`decode_mvk_bench`, M3 Ultra). At 16 tokens the same split also
/// helps two Q8_0 shapes, the 256 x 8192 low-rank projections (43
/// to 2 x 15 us) and 512 x 2048 shared expert pairs (35.7 to
/// 2 x 13 us). Every row still uses the exact one-token reduction.
/// Fast and mixed plans retain their own policy.
#[allow(clippy::too_many_arguments)]
fn encode_mvk_plan(
    e: &FastEnc,
    pipes: &MvkPipe,
    w: &MvWeight,
    w2: Option<&MvWeight>,
    mode: MvMode,
    t: usize,
    x: (Id, usize),
    y: (Id, usize),
    gate: (Id, usize),
    (sx, sy, sgate): (usize, usize, usize),
) {
    let dispatch = |off: usize, n: usize| {
        encode_mvk_t(
            e,
            pipes.pick(n),
            w,
            w2,
            mode,
            n,
            (x.0, x.1 + 4 * off * sx),
            (y.0, y.1 + 4 * off * sy),
            (gate.0, gate.1 + 4 * off * sgate),
            (sx, sy, sgate),
        );
    };
    if t > 8
        && matches!(pipes, MvkPipe::Exact(_))
        && crate::metal::gpu_class() == crate::metal::GpuClass::M3
        && matches!(
            (w.fmt, w.n_out, w.n_in, w2.is_some()),
            (MvFmt::Gguf(GgmlType::Q5_K), 4096.., 2048, false)
                | (MvFmt::Gguf(GgmlType::Q5_K), 2048.., 4096, false)
                | (MvFmt::Gguf(GgmlType::Q8_0), 256, 8192, false)
                | (MvFmt::Gguf(GgmlType::Q8_0), 512, 2048, true)
        )
    {
        let h = t.div_ceil(2);
        dispatch(0, h);
        dispatch(h, t - h);
    } else {
        dispatch(0, t);
    }
}

/// Encodes an exact multi-token matvec (`mvk_*`: a token's outputs are the one-token kernel's
/// bits, see `decode_mvk_matches_single_token`) of `ntok` tokens with the kernel `pick` (pipeline,
/// rows per threadgroup, threads per threadgroup: [`MvkPipe::pick`]): x / y rows `sx` / `sy`
/// floats apart, token t's gate at `gate + t * sgate` floats (0: one gate for all, e.g. the
/// limit of [`MvMode::SiluClampPair`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mvk_t(
    e: &FastEnc,
    (pipe, nr, threads): (Id, usize, usize),
    w: &MvWeight,
    w2: Option<&MvWeight>,
    mode: MvMode,
    ntok: usize,
    x: (Id, usize),
    y: (Id, usize),
    gate: (Id, usize),
    (sx, sy, sgate): (usize, usize, usize),
) {
    let w2 = w2.unwrap_or(w);
    let p = MvkParams {
        m: MvParams {
            n_out: w.n_out as u32,
            n_in: w.n_in as u32,
            mode: mode as u32,
            rows_per_tg: nr as u32,
            w_off: w.data_off,
            s_off: w.scales_off,
            w2_off: w2.data_off,
            s2_off: w2.scales_off,
            o_off: w.offs_off,
            o2_off: w2.offs_off,
            gpr: w.gpr,
            gk: w.gk,
            ldy: 0,
            _p: 0,
        },
        ntok: ntok as u32,
        sx: sx as u32,
        sy: sy as u32,
        sgate: sgate as u32,
    };
    e.pipe(pipe);
    e.buf(w.data, 0, 0);
    e.buf(w.scales, 0, 1);
    e.buf(x.0, x.1, 2);
    e.buf(y.0, y.1, 3);
    e.bytes(&p, 4);
    e.buf(w2.data, 0, 5);
    e.buf(w2.scales, 0, 6);
    e.buf(w.offs, 0, 7);
    e.buf(w2.offs, 0, 8);
    e.buf(gate.0, gate.1, 9);
    e.dispatch((w.n_out.div_ceil(nr), 1), threads);
}

impl MetalBackend {
    /// [`crate::gpu::Backend::matvec_rows`]: every job in one command buffer (a concurrent
    /// encoder: the jobs write disjoint outputs), on the few-rows matvec kernels.
    pub(crate) fn matvec_rows_impl(&self, x: &[f32], t: usize, n_in: usize, jobs: &mut [crate::gpu::RowsJob]) -> bool {
        if jobs.is_empty() || !(1..=4).contains(&t) || x.len() < t * n_in {
            return false;
        }
        let mut ws = Vec::with_capacity(jobs.len());
        let mut y_total = 0;
        for j in jobs.iter() {
            let Some(w) = MvWeight::dense(&j.w, j.dev, j.n_out, n_in) else {
                return false;
            };
            let up = match &j.up {
                Some((u, d)) => match MvWeight::dense(u, d, j.n_out, n_in) {
                    Some(u) if u.fmt == w.fmt => Some(u),
                    _ => return false,
                },
                None => None,
            };
            let Some(pipe) = self.mvt_pipe(w.fmt, n_in) else {
                return false;
            };
            if j.y.len() < t * j.n_out {
                return false;
            }
            for d in std::iter::once(j.dev).chain(j.up.as_ref().map(|u| u.1)) {
                if let Some(mw) = d.downcast_ref::<MetalWeight>() {
                    mw.keep_resident(&self.residency);
                }
            }
            ws.push((w, up, pipe, y_total));
            y_total += t * j.n_out;
        }
        let f = Fns::new(self);
        let mut st = self.staging.lock().unwrap_or_else(|p| p.into_inner());
        let st = &mut *st;
        if !self.ensure_staging(st, t * n_in * 4, y_total * 4) {
            return false;
        }
        let t0 = Instant::now();
        // SAFETY: the staging buffers were just sized for these copies.
        unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), f.contents(st.x) as *mut f32, t * n_in) };
        let t1 = Instant::now();
        let run = || {
            run_concurrent(self, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                for (w, up, (pipe, nr, ks), y_off) in &ws {
                    let w2 = up.as_ref().unwrap_or(w);
                    let p = MvParams {
                        n_out: w.n_out as u32,
                        n_in: n_in as u32,
                        mode: if up.is_some() { MvMode::SiluPair } else { MvMode::Store } as u32,
                        rows_per_tg: *nr as u32,
                        w_off: w.data_off,
                        s_off: w.scales_off,
                        w2_off: w2.data_off,
                        s2_off: w2.scales_off,
                        o_off: w.offs_off,
                        o2_off: w2.offs_off,
                        gpr: w.gpr,
                        gk: w.gk,
                        ldy: t as u32,
                        _p: 0,
                    };
                    e.pipe(*pipe);
                    e.buf(w.data, 0, 0);
                    e.buf(w.scales, 0, 1);
                    e.buf(st.x, 0, 2);
                    e.buf(st.y, y_off * 4, 3);
                    e.bytes(&p, 4);
                    e.buf(w2.data, 0, 5);
                    e.buf(w2.scales, 0, 6);
                    e.buf(w.offs, 0, 7);
                    e.buf(w2.offs, 0, 8);
                    e.buf(st.x, 0, 9);
                    e.dispatch((w.n_out.div_ceil(*nr), 1), 32 * ks);
                }
            })
        };
        // A command buffer in error: the product keeps nothing on the device, so it runs
        // again there, once, and is then the product that did not fail, bit for bit (the
        // caller's on the CPU rounds otherwise, and a reply's logits come through here: the
        // row after a prompt). Failing a second time the request ends with the named error.
        let ok = run().0 || run().0;
        if !ok {
            crate::gpu::pass_lost("a product of a few rows failed a second time when run again (nothing of it is kept)");
        }
        let t2 = Instant::now();
        if ok {
            let yp = f.contents(st.y) as *const f32;
            for (j, (_, _, _, y_off)) in jobs.iter_mut().zip(&ws) {
                // SAFETY: the job's rows were written at its offset of the staging output.
                unsafe { std::ptr::copy_nonoverlapping(yp.add(*y_off), j.y.as_mut_ptr(), t * j.n_out) };
                make_wrong(&mut j.y[..t * j.n_out]);
            }
            pass_ran(&mut []);
        }
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        self.stats.copy_in_ns.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        self.stats.gpu_ns.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
        self.stats.copy_out_ns.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        ok
    }
}

impl MetalBackend {
    /// [`crate::gpu::Backend::markov_greedy`]: per slot, the gather of the previous token's
    /// `w1` row, the `w2` matvec adding the bias to the slot's logits, and the argmax, one after
    /// the other in one command buffer.
    pub(crate) fn markov_greedy_impl(&self, j: &mut crate::gpu::MarkovJob) -> bool {
        let (r, v) = (j.rank, j.vocab);
        let k = j.tokens.len();
        if k == 0 || j.logits.len() < k * v || j.w1.len() < v * r || r > 1024 {
            return false;
        }
        let Some(w2) = MvWeight::new(&j.w2, j.w2_dev, v, r) else {
            return false;
        };
        let Some(w1) = j.w1_dev.downcast_ref::<MetalWeight>() else {
            return false;
        };
        let Some((mv, nr, ks)) = self.mvt_pipe(w2.fmt, r) else {
            return false;
        };
        let (Some(gather), Some(amax)) = (self.named_pipeline("mk_gather"), self.named_pipeline("mk_argmax")) else {
            return false;
        };
        for d in [j.w1_dev, j.w2_dev] {
            if let Some(mw) = d.downcast_ref::<MetalWeight>() {
                mw.keep_resident(&self.residency);
            }
        }
        let f = Fns::new(self);
        let mut st = self.staging.lock().unwrap_or_else(|p| p.into_inner());
        let st = &mut *st;
        // x: the slot's w1 row, then the tokens.
        let tok_off = r.next_multiple_of(4) * 4;
        if !self.ensure_staging(st, tok_off + (k + 1) * 4, k * v * 4) {
            return false;
        }
        // SAFETY: the staging buffers were just sized for these copies.
        unsafe {
            std::ptr::copy_nonoverlapping(j.logits.as_ptr(), f.contents(st.y) as *mut f32, k * v);
            *(f.contents(st.x).add(tok_off) as *mut u32) = j.first;
        }
        let (ok, _) = run_concurrent(self, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
            for i in 0..k {
                let mp = [r as u32, v as u32, i as u32, 0];
                e.pipe(gather);
                e.buf(w1.data.id, w1.data.offset_bytes, 0);
                e.buf(st.x, tok_off, 1);
                e.buf(st.x, 0, 2);
                e.bytes(&mp, 3);
                e.dispatch_flat(r, 1, r.next_multiple_of(32));
                e.barrier();
                let p = MvParams {
                    n_out: v as u32,
                    n_in: r as u32,
                    mode: MvMode::Add as u32,
                    rows_per_tg: nr as u32,
                    w_off: w2.data_off,
                    s_off: w2.scales_off,
                    w2_off: w2.data_off,
                    s2_off: w2.scales_off,
                    o_off: w2.offs_off,
                    o2_off: w2.offs_off,
                    gpr: w2.gpr,
                    gk: w2.gk,
                    ldy: 1,
                    _p: 0,
                };
                e.pipe(mv);
                e.buf(w2.data, 0, 0);
                e.buf(w2.scales, 0, 1);
                e.buf(st.x, 0, 2);
                e.buf(st.y, i * v * 4, 3);
                e.bytes(&p, 4);
                e.buf(w2.data, 0, 5);
                e.buf(w2.scales, 0, 6);
                e.buf(w2.offs, 0, 7);
                e.buf(w2.offs, 0, 8);
                e.buf(st.x, 0, 9);
                e.dispatch((v.div_ceil(nr), 1), 32 * ks);
                e.barrier();
                e.pipe(amax);
                e.buf(st.y, 0, 0);
                e.buf(st.x, tok_off, 1);
                e.bytes(&mp, 2);
                e.dispatch((1, 1), e.fit(1024, 32));
                e.barrier();
            }
        });
        if ok {
            // SAFETY: as above.
            unsafe {
                std::ptr::copy_nonoverlapping(f.contents(st.y) as *const f32, j.logits.as_mut_ptr(), k * v);
                std::ptr::copy_nonoverlapping((f.contents(st.x).add(tok_off) as *const u32).add(1), j.tokens.as_mut_ptr(), k);
            }
            pass_ran(&mut j.logits[..k * v]);
        }
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        ok
    }
}

// ---- Decode plans -------------------------------------------------------------------------------

use crate::gpu::decode::{DecodePlan, Graph, LinMode, Op, Slot, Step, View};
use crate::model::KvFmt;

/// `M2P` of `dec_mamba2`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Mamba2Params {
    nh: u32,
    hd: u32,
    ng: u32,
    ns: u32,
    dt_min: f32,
    dt_max: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnRuleParams {
    nk: u32,
    nv: u32,
    key_dim: u32,
    tiled: u32,
    eps: f32,
    qscale: f32,
    hdk: u32,
    hdv: u32,
}

/// Threads of the one-row norm kernels (`dec_rms_norm`, `dec_add_norm`) for rows of `n`: 8
/// values each, which the kernels load at once with their weights (fewer threads finish sooner
/// than 1024 with fewer values: an RMSNorm of 4096 took 3.6 us instead of 5.1 in a pass).
/// The kind of an op for `OXINFER_DEC_ONLY` (timing experiments).
fn dec_only_kind(op: &MOp) -> &'static str {
    match op {
        MOp::Barrier | MOp::BarrierFrom(_) => "barrier",
        MOp::Norm { .. } | MOp::HcPostNorm { .. } => "norm",
        MOp::Mv { .. } => "mv",
        MOp::Topk { .. } | MOp::Experts { .. } => "moe",
        MOp::QkRope { .. } => "qk",
        MOp::GdnConv { .. } => "gdnc",
        MOp::Mamba2 { .. } => "mamba2",
        MOp::GdnRule { .. } => "gdnr",
        MOp::Glu { .. } | MOp::Ew { .. } | MOp::PleGate { .. } | MOp::LoopBlend { .. } | MOp::Fold { .. } | MOp::BlockConv { .. } => "glu",
        MOp::LoraDown { .. } | MOp::LoraUp { .. } => "lora",
        MOp::Steer { .. } | MOp::NeuronEdit { .. } => "iv",
        MOp::AddNorm { .. } => "norm",
        MOp::Attn { .. } => "attn",
        MOp::QsaKey { .. } | MOp::QsaScore { .. } | MOp::QsaTopk { .. } => "qsa",
        MOp::XHalf { .. } | MOp::Gemm { .. } | MOp::GemmF32 { .. } | MOp::AddRows { .. } => "mv",
        MOp::PfTopk { .. } | MOp::PfExperts(..) => "moe",
        MOp::PfGdn { .. } => "gdn",
        MOp::PfAttn { .. } | MOp::PfFlash { .. } | MOp::PfKvHalf { .. } => "attn",
        MOp::NormHalf { .. } | MOp::AddNormHalf { .. } | MOp::PfMoeTail { .. } => "norm",
        MOp::GluHalf { .. } => "glu",
    }
}

/// `OXINFER_DEC_ONLY=barrier,norm,mv,qk,attn` (timing experiments only: wrong results): whether
/// to encode this op (`gdn`: both Gated DeltaNet kernels, `gdnc` / `gdnr` the conv / the rule).
fn dec_only(op: &MOp) -> bool {
    static ONLY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    ONLY.get_or_init(|| std::env::var("OXINFER_DEC_ONLY").ok())
        .as_ref()
        .is_none_or(|o| {
            let k = dec_only_kind(op);
            o.split(',').any(|x| x == k || (x == "gdn" && k.starts_with("gdn")))
        })
}

fn norm_threads(n: usize) -> usize {
    n.div_ceil(8).next_multiple_of(32).clamp(32, 1024)
}

/// The attention kernel for `n` keys: fewer query heads per threadgroup than the plan's `grp`
/// (more threadgroups, shorter chains) up to 1024 keys, where the shared key and value rows
/// cost little. Each head's arithmetic is the same whatever the grouping, so the results are too.
fn attn_narrow(pipe: Id, grp: usize, narrow: &[Option<Id>; 2], n: usize) -> (Id, usize) {
    let (n1, n2) = attn_narrow_max();
    match narrow {
        [Some(p), _] if n <= n1 => (*p, 1),
        [_, Some(p)] if n <= n2 => (*p, 2),
        _ => (pipe, grp),
    }
}

/// The most keys [`attn_narrow`] (and [`Attv::choose`]) give one and two query heads a
/// threadgroup (`OXINFER_DEC_ATTN_NARROW=N1,N2`): 512 and 1024, on M3-class GPUs 512 and 2048
/// (Muse Glimmer's sliding layers, 16 query heads a key head, at a window of 2048 keys: 64
/// threadgroups of four heads left the 80-core M3 Ultra half idle; two heads a threadgroup,
/// steps at 8k positions 26.4-26.9 -> 26.0-26.3 ms).
fn attn_narrow_max() -> (usize, usize) {
    static M: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("OXINFER_DEC_ATTN_NARROW")
            .ok()
            .and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            })
            .unwrap_or(if crate::metal::gpu_class() == crate::metal::GpuClass::M3 {
                (512, 2048)
            } else {
                (512, 1024)
            })
    })
}

/// The matvec variant (rows per threadgroup, SIMD-groups per row) for a shape: a SIMD-group per
/// 16 chunks of the row, rounded up to a power of two, at most 4 (rows of 2048 values or more
/// in the 32-value formats take 4, each lane then streaming 1-4 chunks). Measured in whole decode passes, where each matvec waits for the previous op: rows
/// of 2048-4096 on 1-2 SIMD-groups (each lane streaming 2-4 chunks) left the passes 1-4.5%
/// slower (Orpheus 3B Q4_K_M 4.70 -> 4.49 ms, Llama 3.2 1B 1.94 -> 1.88 ms) while streaming
/// matvecs without barriers ran as fast either way.
/// Lanes a row of the short-row matvecs (`mvs_<fmt>_<L>`), and their SIMD-groups a threadgroup.
const MVS_LANES: [usize; 4] = [2, 4, 8, 16];
const MVS_KS: usize = 4;

/// The short-row matvec for rows of `n_in` (at most 16 chunks of a specialized format): (rows,
/// SIMD-groups) a threadgroup, as [`encode_mv`] dispatches them and [`MetalBackend::mv_pipe`]
/// names them (`4 * 32 / L` rows). The one-row kernel's results, a quarter to an eighth of its
/// threadgroups and all their lanes busy: Qwen4-35B-A3B's hyper-connection matrices (8192 rows
/// of 256), the shared experts' down projections (rows of 512). `OXINFER_MV_SHORT=0`: off.
pub(crate) fn mv_short(fmt: MvFmt, n_in: usize) -> Option<(usize, usize)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("OXINFER_MV_SHORT").map_or(true, |v| v != "0")) || !fmt.specialized() {
        return None;
    }
    let nch = n_in / fmt.chunk();
    let l = MVS_LANES.into_iter().find(|&l| l >= nch)?;
    (nch > 0 && n_in.is_multiple_of(fmt.chunk())).then_some((MVS_KS * 32 / l, MVS_KS))
}

pub(crate) fn mv_variant(fmt: MvFmt, n_in: usize) -> (usize, usize) {
    if !fmt.specialized() {
        return (2, 4); // the only variant compiled for the generic kernel
    }
    let nch = n_in / fmt.chunk();
    (1, (nch / 16).clamp(1, 4).next_power_of_two().min(4))
}

/// Rows a threadgroup of a one-token matvec on M3-class GPUs where more than one is faster
/// (`mv_<fmt>_<rows>_4`; None: [`mv_variant`]'s one row). Each row's sums are those of the
/// one-row kernel whatever the rows (the same chunks a lane, in the same order, the same
/// reductions), so this changes no bits (`decode_mv_rows_do_not_change_bits`); a lane loads
/// each chunk of x once for its rows. Single matrices (not gate / up pairs, which read x for
/// two rows already) of at least 4096 x 4096 split over four SIMD-groups, measured with
/// `decode_mv_bench` on an M3 Ultra. With packed scale loads Q4_K is faster at one
/// row on the common 4096-wide projections (4096 x 4096: 18.8 → 16.9 us, 4096 x 12288:
/// 44.9 → 42.0 us), but vocabulary heads still benefit from four. Earlier measurements
/// of two rows vs one: q4 4096 x 12288 384 → 523 GB/s, Q4_0 and Q8_0 2-5% faster.
/// IQ4_XS uses four rows from 48M weights (12288 x 4096 521 → 587 GB/s).
/// Q6_K, bf16 and F16 are fastest with one row.
/// For Q8_0 with a hidden size of 2048, two rows also help the vocabulary
/// head and the larger projections (M3 Ultra, 248168 x 2048: 695 to 675 us,
/// 8192 x 2048: 27.7 to 27.0 us). Keep a single row for smaller projections.
/// MLX8 (M3 Ultra): two rows lift 12288 x 4096 from 732 to 746 GB/s and
/// the head (65536 x 4096) from 777 to 787 GB/s.
/// `OXINFER_MV_ROWS=0`: one row everywhere.
pub(crate) fn mv_rows(fmt: MvFmt, n_out: usize, n_in: usize, ks: usize, pair: bool, simd_ultra: bool) -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("OXINFER_MV_ROWS").map_or(true, |v| v != "0"))
        || pair
        || ks != 4
        || !fmt.specialized()
        || crate::metal::gpu_class() != crate::metal::GpuClass::M3
    {
        return None;
    }
    use GgmlType::*;
    if fmt == MvFmt::Gguf(Q8_0) && matches!((n_out, n_in), (32768.., 2048) | (8192, 2048) | (2048, 4096)) {
        return Some(2);
    }
    if n_out < 4096 || n_in < 4096 {
        return None;
    }
    if simd_ultra
        && matches!(
            (fmt, n_out, n_in),
            (MvFmt::Gguf(Q4_K), 4096 | 8192 | 12288, 4096) | (MvFmt::Gguf(Q4_K), 4096, 12288)
        )
    {
        return None;
    }
    let head = n_out >= 32768;
    match fmt {
        MvFmt::Gguf(Q4_K | Q5_K) => Some(if head { 4 } else { 2 }),
        MvFmt::Q4 | MvFmt::Gguf(Q4_0 | Q8_0 | MLX8) => Some(2),
        MvFmt::Gguf(IQ4_XS) if n_out * n_in >= 48 << 20 => Some(4),
        _ => None,
    }
}

/// Parameters of `dec_rms_norm` (`NP` in the shader).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NormParams {
    pub(crate) n: u32,
    pub(crate) eps: f32,
    pub(crate) has_w: u32,
    pub(crate) add: u32,
    pub(crate) x_stride: u32,
    pub(crate) o_stride: u32,
    pub(crate) pre: f32,
    pub(crate) _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkParams {
    nh: u32,
    nkv: u32,
    hd: u32,
    half_rot: u32,
    q_stride: u32,
    k_off: u32,
    v_off: u32,
    pos: u32,
    interleaved: u32,
    has_qn: u32,
    has_kn: u32,
    eps: f32,
    v_norm: u32,
    v_from_k: u32,
    _p: [u32; 2],
}

/// A `MOp::QkRope` folded into the `MOp::Attn` reading its queries (one-token plans; see
/// `dec_attnr_*` in metal_decode.metal): the fused kernels (as `MOp::Attn`'s `pipe` and
/// `narrow`) and the QkRope's operands.
#[derive(Clone)]
struct AttnRope {
    pipe: Id,
    narrow: [Option<Id>; 2],
    qkv: usize,
    qo: usize,
    qn: Option<usize>,
    kn: Option<usize>,
    p: QkParams,
    cs: usize,
}

/// `dec_attv_*` / `dec_attvr_*` (one-token attention split finely over the keys, the chunks
/// merged by the last of a head's threadgroups): the kernels for the op's query heads per
/// threadgroup and its narrow ones (as `MOp::Attn::pipe` / `narrow`), the fused-RoPE ones when
/// the op has its QkRope, and the policy read as the plan is built: up to `max_n` keys
/// (`OXINFER_DEC_ATTV=0`: never; `OXINFER_DEC_ATTV_MAX`), chunks of `cmin` keys at least
/// (`OXINFER_DEC_ATTV_CMIN`) and about `tgs` threadgroups (`OXINFER_DEC_ATTV_TGS`). (No kernel
/// for G * D > 32: heads of 512 four at a time spilled, 2-4x slower than `dec_attn_*` at 2-4k
/// keys in `dec_attv_matches_attn`'s timings; those take `dec_attn_*` past the narrow ranges.)
#[derive(Clone)]
struct Attv {
    pipe: Option<Id>,
    narrow: [Option<Id>; 2],
    r: Option<(Option<Id>, [Option<Id>; 2])>,
    /// The head size / 32.
    d: usize,
    max_n: usize,
    cmin: usize,
    tgs: usize,
}

/// Counters of `dec_attv_*` (one per head group) at the end of each token's split-attention
/// region.
const ATTV_CNT: usize = 128;

impl Attv {
    fn new(be: &MetalBackend, kt: &str, d: usize, grp: usize, narrow: &[Option<Id>; 2]) -> Option<Box<Attv>> {
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        // (M3-class GPUs: every length. Muse Glimmer's global layers at 32k positions, with
        // the narrow kernels above: steps 28.5 -> 27.7 ms.)
        let m3 = crate::metal::gpu_class() == crate::metal::GpuClass::M3;
        let max_n = env("OXINFER_DEC_ATTV_MAX", if m3 { usize::MAX } else { 4096 });
        if std::env::var("OXINFER_DEC_ATTV").is_ok_and(|v| v == "0") || max_n == 0 {
            return None;
        }
        let nw = [1, 2].map(|n| (n < grp).then(|| be.named_pipeline(&format!("dec_attv_{kt}{d}_{n}"))).flatten());
        if nw.iter().zip(narrow.iter()).any(|(a, b)| a.is_some() != b.is_some()) {
            return None;
        }
        Some(Box::new(Attv {
            pipe: (grp * d <= 32)
                .then(|| be.named_pipeline(&format!("dec_attv_{kt}{d}_{grp}")))
                .flatten(),
            narrow: nw,
            r: None,
            d,
            max_n,
            cmin: env("OXINFER_DEC_ATTV_CMIN", 32).max(8),
            tgs: env("OXINFER_DEC_ATTV_TGS", 64).max(1),
        }))
    }

    /// The fused-RoPE kernels (`dec_attvr_*`), as `AttnRope`'s.
    fn with_rope(&mut self, be: &MetalBackend, kt: &str, d: usize, grp: usize) -> Option<()> {
        let nw = [1, 2].map(|n| (n < grp).then(|| be.named_pipeline(&format!("dec_attvr_{kt}{d}_{n}"))).flatten());
        if nw.iter().zip(self.narrow.iter()).any(|(a, b)| a.is_some() != b.is_some()) {
            return None;
        }
        let full = (grp * d <= 32)
            .then(|| be.named_pipeline(&format!("dec_attvr_{kt}{d}_{grp}")))
            .flatten();
        if full.is_some() != self.pipe.is_some() {
            return None;
        }
        self.r = Some((full, nw));
        Some(())
    }

    /// For `n` keys of `nh` query heads: the kernel (fused with the RoPE or not), its query heads
    /// per threadgroup, the keys per chunk and the chunks, or None for `dec_attn_*`. The same for
    /// a one-token step and a multi-token plan's token at the same position (the same sums).
    fn choose(&self, grp: usize, n: usize, rope: bool, nh: usize) -> Option<(Id, usize, usize, usize)> {
        if n > self.max_n || n == 0 {
            return None;
        }
        let (full, nw) = match (rope, &self.r) {
            (false, _) => (self.pipe, &self.narrow),
            (true, Some((p, nw))) => (*p, nw),
            (true, None) => return None,
        };
        // (`attn_narrow`'s choice.)
        let (n1, n2) = attn_narrow_max();
        let (pipe, grp) = match nw {
            [Some(p), _] if n <= n1 => (*p, 1),
            [_, Some(p)] if n <= n2 => (*p, 2),
            _ => (full?, grp),
        };
        if nh / grp > ATTV_CNT || grp * self.d > 32 {
            return None;
        }
        let want = self.tgs.div_ceil(nh / grp).clamp(1, ATTN_MAX_SPLIT);
        let chunk = n
            .div_ceil(want)
            .next_multiple_of(8)
            .max(self.cmin)
            .max(n.div_ceil(ATTN_MAX_SPLIT).next_multiple_of(8));
        Some((pipe, grp, chunk, n.div_ceil(chunk)))
    }
}

/// Whether one-token plans fold each QkRope into the attention after it (`OXINFER_DEC_ATTN_ROPE=0`:
/// not; read as each plan is built).
fn dec_attn_rope() -> bool {
    std::env::var("OXINFER_DEC_ATTN_ROPE").map_or(true, |v| v != "0")
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnParams {
    nh: u32,
    nkv: u32,
    len: u32,
    lo: u32,
    scale: f32,
    has_gate: u32,
    g_stride: u32,
    g_off: u32,
    nsplit: u32,
    chunk: u32,
    _p: [u32; 2],
}

/// `dec_qsa_key` parameters (metal_qsa.metal).
#[repr(C)]
#[derive(Clone, Copy)]
struct QsaKeyParams {
    d: u32,
    r: u32,
    half_rot: u32,
    pos: u32,
    t: u32,
    eps: f32,
    inv_r: f32,
    k_stride: u32,
    cs_stride: u32,
    _p: [u32; 3],
}

/// `dec_qsa_score` parameters (metal_qsa.metal).
#[repr(C)]
#[derive(Clone, Copy)]
struct QsaScoreParams {
    nh: u32,
    d: u32,
    half_rot: u32,
    pos: u32,
    r: u32,
    eps: f32,
    scale: f32,
    q_stride: u32,
}

/// The specialized score kernel reads a pair of key components per lane. Both
/// one-token and multi-token plans dispatch the same number of lanes per block.
fn qsa_scorer(nh: usize, d: usize) -> (&'static str, usize) {
    match (nh, d) {
        (4, 128) => ("dec_qsa_score4", 4),
        _ => ("dec_qsa_score", 1),
    }
}

/// Most key chunks a head's attention is split into (`AttnParams::nsplit`).
const ATTN_MAX_SPLIT: usize = 64;

/// Prefill plans: tokens per multi-token matvec (shapes without a GEMM).
const PF_MV_TOKENS: usize = 16;
/// Prefill plans: barrier resources of the GEMM scratch (half rows, outputs).
const PF_RES: usize = KV_RES * 4;

/// The sparse attention of a token at `pos` under QSA (`MOp::Attn::sel`): the kernel, the arena
/// offset of its positions and their count, or None while every block fits the budget (dense).
fn qsa_list(sel: &Option<(Id, usize, usize, usize, usize)>, pos: usize) -> Option<(Id, usize, usize)> {
    let &(pipe, off, r, top, _) = sel.as_ref()?;
    let nb = (pos + 1) / r;
    (nb > top).then(|| (pipe, off, top * r + pos + 1 - nb * r))
}

/// A compiled op: byte offsets into the plan's activation arena (`a`) or constants (`c`).
#[derive(Clone)]
enum MOp {
    Barrier,
    /// Multi-token decode plans: a barrier in steps of at least this many tokens only (see
    /// [`dec_kbar`]).
    BarrierFrom(usize),
    /// A hyper-connection write and the per-stream norms after it (`dec_hc_post_norm`): x, y, inj
    /// and out arena offsets, the norms' weights (each stream's row) in the constants, the
    /// write's `dec_ew` parameters, and (multi-token plans) the x, y, inj, out token strides in
    /// floats.
    HcPostNorm {
        pipe: Id,
        x: usize,
        y: usize,
        inj: usize,
        out: usize,
        w: usize,
        p: NormParams,
        hp: [f32; 4],
        hc: usize,
        threads: usize,
        ts: [u32; 4],
    },
    Norm {
        pipe: Id,
        x: usize,
        out: usize,
        w: Option<usize>,
        p: NormParams,
        rows: usize,
        threads: usize,
        /// Multi-token plans: the x and out token strides in floats, and whether the kernel takes
        /// the tokens as rows (one row per token) rather than one dispatch per token.
        t: Option<(usize, usize, bool)>,
        /// Multi-token plans of rows with weights of their own (Nemotron-H's grouped norm):
        /// `dec_rms_norm_rt`, every token's rows in one dispatch.
        rt: Option<Id>,
    },
    Mv {
        pipe: Id,
        nr: usize,
        ks: usize,
        w: MvWeight,
        w2: Option<MvWeight>,
        x: usize,
        y: usize,
        mode: MvMode,
        /// AddGated: the scalar gate's arena offset.
        gate: usize,
        /// Multi-token plans: the kernels and the x, y, gate strides in floats.
        t: Option<(MvkPipe, u32, u32, u32)>,
        /// Multi-token plans without `t` (the MoE router, hyper-connection reads): the x, y and
        /// gate strides in bytes, the single-token kernel then running once per token.
        each: (usize, usize, usize),
    },
    Topk {
        pipe: Id,
        logits: usize,
        sel: usize,
        n: u32,
        k: u32,
        scale: Option<usize>,
        /// Sigmoid routing: `scale` holds the selection bias then the scale.
        sigmoid: bool,
        /// Softmax routing over all `n` logits, not renormalized over the `k` (`Op::Route`'s
        /// `renorm` false).
        all: bool,
        /// Multi-token plans: the logits and selection strides in bytes (one dispatch per token).
        t: Option<(usize, usize)>,
        /// 1: the k rounds over the whole threadgroup (`OXINFER_DEC_TOPK=0`), not the SIMD-groups'
        /// own top k first.
        slow: u32,
    },
    Experts {
        pair: Id,
        sum: Id,
        /// Address tables (gate or fused gate/up, up, down).
        tabs: [Id; 3],
        fused: bool,
        gelu: bool,
        /// Ungated squared-ReLU experts (one-token plans).
        relu2: bool,
        add: bool,
        /// (row bytes or offset groups, blocks per group) of gate / up and of down.
        g: (u32, u32),
        d: (u32, u32),
        /// The rows and the threads a threadgroup of the pair and of the sum kernel (one row of
        /// 32 threads but on tiled copies: `mvxt_*`).
        nr: [(usize, usize); 2],
        x: usize,
        sel: usize,
        act: usize,
        y: usize,
        h: usize,
        inter: usize,
        k: usize,
        /// Neuron edits between the two kernels: (pipeline, hot offset, entries).
        edit: Option<(Id, usize, u32)>,
        /// Multi-token plans: the x, selection, activation and y strides in bytes (each token's
        /// experts with the single-token kernels' arithmetic: tokens route to different experts).
        t: Option<[usize; 4]>,
        /// Multi-token plans: the sum kernel of several tokens (`_bsum`: every token's sums in
        /// one dispatch), if any.
        tb: Option<Id>,
        /// Runtime LoRA updates of the experts (`Experts::lora`).
        lora: Option<Box<XLora>>,
        /// Decode plans: the router's top k in the pair kernel (`_pairr` / `_pairsr`, which
        /// write `sel` for the sums): the logits' arena offset, their count, k and (multi-token
        /// plans) the logits' token stride in bytes.
        route: Option<(usize, u32, u32, usize)>,
        /// Decode plans: a shared expert's down rows encoded beside the pair kernel, before the
        /// sums add into the same y (see `dec_moe_fuse`).
        side: Option<Box<MOp>>,
        /// With `side` storing a gated shared expert's raw rows: the gate's arena offset and
        /// (multi-token plans) its token stride in bytes (the sums then take
        /// `MvMode::SumAddGated`).
        sum_gate: Option<(usize, usize)>,
    },
    QkRope {
        pipe: Id,
        qkv: usize,
        qo: usize,
        kv: usize,
        qn: Option<usize>,
        kn: Option<usize>,
        p: QkParams,
        /// Prefill plans: the arena offsets of the half key and value rows to write as well, and
        /// their positions (`MOp::PfFlash::half`).
        half: Option<(usize, usize, usize)>,
        /// Where this op's RoPE table starts in the step's cos / sin floats.
        cs: usize,
        /// Multi-token plans: the pipeline, the qkv and query-output strides in floats, and the
        /// arena offset of this table's per-token cos / sin rows.
        t: Option<(Id, u32, u32, usize)>,
    },
    AddNorm {
        pipe: Id,
        y: usize,
        x: usize,
        out: usize,
        wy: usize,
        wn: usize,
        p: [u32; 4],
        threads: usize,
        /// Multi-token plans: the pipeline and the y, x, out strides.
        t: Option<(Id, [u32; 4])>,
        /// One-token plans: a norm added into y first (`dec_norm_add_norm`): its input's arena
        /// offset, its weight's constants offset and its parameters.
        pre: Option<(usize, usize, NormParams)>,
    },
    Ew {
        pipe: Id,
        a: usize,
        b: usize,
        out: usize,
        n: u32,
        p: [f32; 4],
        /// Multi-token plans: the pipeline and the a, b, out strides.
        t: Option<(Id, [u32; 4])>,
    },
    Glu {
        pipe: Id,
        g: usize,
        u: usize,
        out: usize,
        n: u32,
        gelu: u32,
        /// Multi-token plans: the pipeline and the g, u, out strides.
        t: Option<(Id, [u32; 4])>,
    },
    /// `Op::Fold`: a Hadamard-folded weight's input transform (`dec_fold`, a threadgroup per
    /// rotation block and token); `signs` in the constants.
    Fold {
        pipe: Id,
        x: usize,
        out: usize,
        signs: usize,
        p: FoldParams,
    },
    /// `Op::LoraDown`: partial sums of `u = A x` (`lora_down`, a threadgroup per chunk, component
    /// and token); `a` in the constants.
    LoraDown {
        pipe: Id,
        a: usize,
        x: usize,
        u: usize,
        p: LoraParams,
    },
    /// `Op::LoraUp`: `y += g sum_k u_k S_k bt_k` (`lora_up`, 256 outputs per threadgroup);
    /// `bt`, `sc` in the constants, the strengths at `MetalPlan::strengths` in the arena.
    LoraUp {
        pipe: Id,
        bt: usize,
        sc: usize,
        u: usize,
        y: usize,
        gate: Option<usize>,
        p: LoraParams,
    },
    /// See `Op::PleGate`.
    PleGate {
        pipe: Id,
        k: usize,
        q: usize,
        v: usize,
        out: usize,
        n: u32,
        hc: u32,
        /// Multi-token plans: the pipeline and the k, q, v, out strides.
        t: Option<(Id, [u32; 4])>,
    },
    /// See `Op::BlockConv` (`base`: constants offset; `p`: n, taps, group, first row; `ts`:
    /// the x, k, out strides).
    BlockConv {
        pipe: Id,
        x: usize,
        k: usize,
        base: usize,
        out: usize,
        p: [u32; 4],
        ts: [u32; 4],
    },
    /// See `Op::LoopBlend` (`coef`: constants offset; `p`: n, hc, has_u, eps bits).
    LoopBlend {
        pipe: Id,
        a: usize,
        u: usize,
        v: usize,
        out: usize,
        coef: usize,
        hc: u32,
        p: [u32; 4],
        /// Multi-token plans: the pipeline and the a, u, v, out strides.
        t: Option<(Id, [u32; 4])>,
    },
    Steer {
        pipe: Id,
        x: usize,
        hot: usize,
        cold: usize,
        p: [u32; 4],
    },
    NeuronEdit {
        pipe: Id,
        act: usize,
        hot: usize,
        n: u32,
    },
    GdnConv {
        pipe: Id,
        x: usize,
        out: usize,
        state: usize,
        w: usize,
        dim: u32,
        kc: u32,
        /// Multi-token plans: the pipeline and the x, out strides.
        t: Option<(Id, u32, u32)>,
        /// Mamba-2's bias (constants offset; `dec_mamba_conv`, or the multi-token kernels' flag).
        bias: Option<usize>,
    },
    /// Mamba-2's state update (`dec_mamba2`).
    Mamba2 {
        pipe: Id,
        xbc: usize,
        z: usize,
        dt: usize,
        out: usize,
        state: usize,
        /// `a | d | dt_bias` in the constants.
        cst: usize,
        p: Mamba2Params,
        /// Multi-token plans: `dec_mamba2_t` and its `ts` (the tokens set per step; the xbc, z / dt
        /// and out strides).
        t: Option<(Id, [u32; 4])>,
        /// Prefill plans: the chunked scan's pipelines (`pf_ssd_chunk`, `pf_ssd_state`) and the
        /// arena offset of the chunks' states.
        ssd: Option<(Id, Id, usize)>,
    },
    GdnRule {
        pipe: Id,
        c: usize,
        z: usize,
        b: usize,
        a: usize,
        out: usize,
        state: usize,
        cst: usize,
        p: GdnRuleParams,
        /// Threads a threadgroup of the kernels chosen ([`MetalBackend::gdn_rule_kernels`]).
        threads: u32,
        /// Multi-token plans: the pipeline and the c, projection (z / b / a), out strides.
        t: Option<(Id, u32, u32, u32)>,
    },
    Attn {
        /// Query heads per threadgroup.
        grp: usize,
        pipe: Id,
        /// The kernels with 1 and 2 query heads per threadgroup (when `grp` is larger), for
        /// shorter contexts (see [`attn_narrow`]).
        narrow: [Option<Id>; 2],
        combine: Id,
        q: usize,
        out: usize,
        kv: usize,
        gate: Option<usize>,
        window: Option<usize>,
        p: AttnParams,
        threads: usize,
        hd: u32,
        /// Multi-token plans: the query, output and gate strides in bytes (one dispatch per
        /// token, each attending to the positions up to its own).
        t: Option<(usize, usize, usize)>,
        /// A draft block's span (see `Op::Attend::block`).
        block: Option<(bool, usize, bool)>,
        /// QSA (`Op::AttendSel`): the sparse kernel, the arena offset of the positions, the block
        /// size, the blocks kept and the positions' token stride in bytes.
        sel: Option<(Id, usize, usize, usize, usize)>,
        /// One-token plans: the `MOp::QkRope` before it folded in (`dec_attnr_*`).
        rope: Option<Box<AttnRope>>,
        /// `dec_attv_*` (see [`Attv`]).
        v: Option<Box<Attv>>,
    },
    /// See `Op::QsaKey`: `cs` is where the block-start RoPE table starts in a step's cos / sin
    /// floats; multi-token plans: the arena offset of that table's per-token rows.
    QsaKey {
        pipe: Id,
        k: usize,
        kv: usize,
        w: usize,
        p: QsaKeyParams,
        cs: usize,
        t: Option<usize>,
    },
    /// The scores of `Op::QsaSelect` (none while the blocks fit the budget `top`). Multi-token
    /// plans: the query stride in bytes, the bytes of the score region, the arena offset of the
    /// RoPE rows, and the selection too (`QsaTopk`'s pipeline, the arena offset and stride in
    /// bytes of the positions): the tokens' score rows, each as long as the step needs, cycle
    /// through the region, groups of tokens scored then selected between barriers.
    QsaScore {
        pipe: Id,
        lanes: usize,
        q: usize,
        kv: usize,
        w: usize,
        p: QsaScoreParams,
        top: usize,
        cs: usize,
        scores: usize,
        t: Option<(usize, usize, usize)>,
        sel: Option<(Id, usize, usize)>,
    },
    /// The selection of `Op::QsaSelect` (single-token plans; multi-token ones select in
    /// `QsaScore`).
    QsaTopk {
        pipe: Id,
        scores: usize,
        sel: usize,
        top: usize,
        r: usize,
    },
    /// Prefill plans ([`MetalBackend::build_plan_pf`]): rows of `x` (`stride` floats apart, `n`
    /// each) to the GEMM scratch as scaled half rows (see `x_half`).
    XHalf {
        pipe: Id,
        x: usize,
        stride: u32,
        n: u32,
    },
    /// Prefill plans: `Norm` of token rows (`pf_norm_half`) that also leaves their half rows in
    /// the GEMM scratch, as `XHalf` would (`p._p` = 1: only those, when nothing reads the f32
    /// rows).
    NormHalf {
        pipe: Id,
        x: usize,
        out: usize,
        w: Option<usize>,
        p: NormParams,
    },
    /// Prefill plans: `AddNorm` with a next norm, of token rows (`pf_add_norm_half`; `p` as
    /// `AddNorm`'s, `ts` the y, x, out strides then 1 when nothing reads the f32 out rows), that
    /// also leaves the out rows' half rows in the GEMM scratch.
    AddNormHalf {
        pipe: Id,
        y: usize,
        x: usize,
        out: usize,
        wy: usize,
        wn: usize,
        p: [u32; 4],
        ts: [u32; 4],
        /// More norms of the new x (see `pf_norm_absorb`): how many, their outputs' strides, and
        /// bit j set when norm j has weights; their outputs and weights.
        ex: [u32; 4],
        ex_out: [usize; 2],
        ex_w: [usize; 2],
    },
    /// Prefill plans: a Gemma 4 MoE layer's tail (`pf_moe_tail`, see `pf_moe_tails`): the routed
    /// experts `ex`'s outputs combined from the staging, the post norms (weights `wd`, `we`) of
    /// the dense output `y` and of the experts' added, then `AddNormHalf`'s step on that sum
    /// (`y`, `x`, `out`, `wy`, `wn`, `p`, `ts` as there).
    PfMoeTail {
        pipe: Id,
        ex: usize,
        wd: usize,
        we: usize,
        y: usize,
        x: usize,
        out: usize,
        wy: usize,
        wn: usize,
        p: [u32; 4],
        ts: [u32; 4],
    },
    /// Prefill plans: `Glu` of token rows (`pf_glu_half`; `ts` the g, u, out strides, then 1 when
    /// nothing reads the f32 rows, which are then not stored) that also leaves their half rows in
    /// the GEMM scratch.
    GluHalf {
        pipe: Id,
        g: usize,
        u: usize,
        out: usize,
        n: u32,
        gelu: u32,
        ts: [u32; 4],
    },
    /// Prefill plans: `y = W x` (`y += W x` with `add`) on the matrix units from the scratch half
    /// rows, into rows `ldy` floats apart (0: `n_out`). Pipelines and outputs per threadgroup for
    /// 128-, 32- and 64-row tiles.
    Gemm {
        pipes: [(Id, usize); 3],
        narrow: Option<super::NarrowTiles>,
        data: Id,
        scales: Id,
        w_off: u32,
        s_off: u32,
        offs: Option<(Id, [u32; 4])>,
        n_out: usize,
        n_in: usize,
        y: usize,
        ldy: u32,
        add: bool,
        /// A gate / up pair with its SwiGLU in the stores (`mmap_*`, `pipes` theirs; `n_out` the
        /// GLU's width): the up weight's data and scales, and its w_off and s_off.
        pair: Option<(Id, Id, [u32; 4])>,
        /// GPUs without matrix units, narrow outputs: the split-K pipeline (`<kernel>_k`), the
        /// parts' sum (`mma_splitk_sum`) and the arena offset of the parts (`PF_RES + 4`; see
        /// [`pf_split`]).
        split: Option<(Id, Id, usize)>,
    },
    /// Prefill plans: `y = W x` with f32 weights in the constants (`gemm_f32`, 64 x 64 tiles; the
    /// MoE routers), x rows `n_in` apart, y rows `n_out` apart.
    GemmF32 {
        pipe: Id,
        w: usize,
        x: usize,
        y: usize,
        n_out: usize,
        n_in: usize,
    },
    /// Prefill plans: `y += x * sigmoid(gate)` per token (`pf_add_rows`; ts as the kernel's).
    AddRows {
        pipe: Id,
        y: usize,
        x: usize,
        gate: usize,
        n: u32,
        ts: [u32; 4],
    },
    /// Prefill plans: the routers' top-k of every token in one dispatch (`pf_topk`).
    PfTopk {
        pipe: Id,
        logits: usize,
        sel: usize,
        n: u32,
        k: u32,
        scale: Option<usize>,
        ts: [u32; 4],
        /// Sigmoid routing (`scale`: the selection bias then the scale, as `MOp::Topk`'s).
        sigmoid: bool,
        /// As `MOp::Topk`'s.
        all: bool,
    },
    /// Prefill plans: routed experts as grouped matrix-unit GEMMs over the tokens of each expert;
    /// the step reads the routing back first (index into `MetalPlan::pf`'s experts). The second
    /// field is the phase encoded ([`PF_X_ALL`]: all of them, with barriers between; else one of
    /// the device-routed phases 0-5: routing, gather, gate / up, activation, down, combine).
    PfExperts(usize, u8),
    /// Prefill plans: the Gated DeltaNet rule over the chunk (`pf_gdn_rule`), then its gated norm.
    PfGdn {
        rule: Id,
        norm: Id,
        c: usize,
        ba: usize,
        z: usize,
        out: usize,
        state: usize,
        cst: usize,
        norm_w: usize,
        p: GdnRuleParams,
        /// Strides of c, b / a, out; of z.
        ts: [u32; 3],
        zs: u32,
        eps: f32,
        sigmoid: bool,
    },
    /// Prefill plans: causal (optionally windowed) attention of every token of the chunk on the
    /// SIMD-group matrices (`pff_<hd>`); `a`: the shader's `PFF` without the start position and
    /// token count; `qt` queries and `threads` threads per threadgroup.
    PfFlash {
        /// The cache holds half rows: `pipe` reads them (as `half`'s rows) at any length.
        cache_half: bool,
        pipe: Id,
        qt: usize,
        threads: usize,
        q: usize,
        out: usize,
        kv: usize,
        gate: usize,
        nh: usize,
        a: [u32; 12],
        /// `pfm_*`: the arena offsets of the half key and value rows and their positions; a
        /// step past them takes `alt` (`pff_*`: pipeline, queries and threads per threadgroup).
        half: Option<(usize, usize, usize)>,
        alt: (Id, usize, usize),
    },
    /// Prefill plans: the cache positions before the chunk (from `window` before it, 0: all) as
    /// half rows for `pfm_*` (`pf_kv_half`; `n4` float4s per row).
    PfKvHalf {
        pipe: Id,
        kv: usize,
        kh: usize,
        vh: usize,
        n4: u32,
        window: usize,
        cap: usize,
    },
    /// Prefill plans: attention of every token of the chunk (`pfa_D_G`), dense or QSA.
    PfAttn {
        pipe: Id,
        grp: usize,
        q: usize,
        out: usize,
        kv: usize,
        gate: usize,
        sel: usize,
        p: AttnParams,
        /// `PFA` without the start position.
        a: [u32; 8],
    },
}

/// `dec_fold` parameters (see the shader's `FoldP`): the row width, the rotation block, the
/// value-head permutation (head width, key heads, repeat; a head width of 0: none), the token
/// strides of x and out, whether there are signs, `1 / sqrt(block)`, and whether the rotation is
/// ConvRot's regular one.
#[repr(C)]
#[derive(Clone, Copy)]
struct FoldParams {
    n: u32,
    block: u32,
    hd: u32,
    nk: u32,
    rep: u32,
    xs: u32,
    os: u32,
    has_signs: u32,
    scale: f32,
    _p: [u32; 3],
}

/// `lora_down` / `lora_up` parameters (see the shader's `LoraP`).
#[repr(C)]
#[derive(Clone, Copy)]
struct LoraParams {
    n_in: u32,
    r: u32,
    n_out: u32,
    xs: u32,
    us: u32,
    ys: u32,
    gs: u32,
    has_gate: u32,
}

/// One stack of expert LoRA updates in the constants (`LoraStack`): A, B^T, strength ids.
#[derive(Clone)]
struct XStack {
    a: usize,
    bt: usize,
    sc: usize,
    r: u32,
}

/// The LoRA updates of an `MOp::Experts` (see `Experts::lora`): the pipelines, the stacks, and
/// the arena offsets of the raw gate / up outputs and of the low-rank scratch (token strides in
/// bytes for multi-token plans).
#[derive(Clone)]
struct XLora {
    down: Id,
    act: Id,
    up: Id,
    gate_up: Option<XStack>,
    dn: Option<XStack>,
    raw: usize,
    u: usize,
    t: [usize; 2],
}

/// The routed experts of a prefill plan's MoE layer (`MOp::PfExperts`): grouped GEMM pipelines,
/// the experts' address tables (data, scales), GGUF row bytes, and the activations.
struct PfExperts {
    /// Grouped GEMM pipelines (tiles of 32, 128 and 16 rows, see `super::GroupedRows`).
    pipes: ([Id; 3], [Id; 3]),
    /// The grouped pair GEMMs with the activation in their stores (`mmagp_*`, gate and up in one
    /// tensor, or `mmagq_*`; `OXINFER_PF_XPAIR=0` keeps the gate / up GEMMs and `silu_half`),
    /// the up rows' byte offset and scale offset in a fused tensor.
    pair: Option<([Id; 3], u32, u32)>,
    up: Option<([Id; 3], u32)>,
    tabs: [Id; 3],
    row_bytes: (u32, u32),
    x: usize,
    x_stride: u32,
    sel: usize,
    sel_stride: usize,
    y: usize,
    y_stride: u32,
    h: usize,
    inter: usize,
    k: usize,
    n_exp: usize,
    /// GELU-tanh experts (Gemma 4), else SiLU.
    gelu: bool,
    /// Ungated squared-ReLU experts (Nemotron-H): `inter` up rows per expert (the gate tables),
    /// `relu(u)^2` for the down projection.
    relu2: bool,
    /// The combine adds to `y` (a shared expert wrote it first).
    add: bool,
    /// Runtime LoRA updates of the experts (`Experts::lora`).
    lora: Option<PfXLora>,
    /// Whether the experts' outputs are combined into `y` here (else by the layer's
    /// `MOp::PfMoeTail`, from the staging).
    combine: bool,
}

/// The LoRA updates of a prefill plan's routed experts: `pfx_lora_down` / `pfx_lora_add`, the
/// gate / up and down stacks, and the larger rank.
struct PfXLora {
    down: Id,
    add: Id,
    gate_up: Option<XStack>,
    dn: Option<XStack>,
    r: usize,
}

/// A prefill plan's state beyond a multi-token plan's: arena offsets of the GEMM scratch (half
/// rows, their scales), the routed experts of each MoE layer and their staging buffer (one
/// layer at a time: the step waits for the routing before each).
struct PfState {
    xh: usize,
    rs: usize,
    tmp: usize,
    experts: Vec<PfExperts>,
    /// The device routing pipeline (`pf_route`), when the MoE layers route on the GPU.
    route: Option<Id>,
    /// Staging: the buffer and offsets of src, tiles, slots, xh, rs, gu, ah, rs2, o, each row's
    /// expert, the LoRA scratch and the routing's dispatch sizes.
    stage: Id,
    st: [usize; 12],
    max_rows: usize,
    max_tiles: usize,
}

pub(crate) struct MetalPlan<'b> {
    be: &'b MetalBackend,
    f: Fns,
    arena: Id,
    consts: Id,
    /// Arena offset of the split-attention partials.
    part: usize,
    /// Buffers made for the plan (expert tables), released with it.
    owned: Vec<Id>,
    /// Expert weight spans shared with the model's other plans (`MetalBackend::wrap_shared`).
    shared: Vec<Id>,
    /// Buffers reached only through addresses, made resident on every step when the queue has
    /// no residency set.
    indirect: Vec<Id>,
    ops: Vec<MOp>,
    head_from: usize,
    input: usize,
    /// Floats of the input per token.
    n_input: usize,
    hidden: (usize, usize),
    logits: Option<(usize, usize)>,
    /// Tokens per step at most (1: a single-token plan), and the byte strides between the
    /// tokens' rows of the input, the hidden state, the logits, the second input and the
    /// capture.
    tokens: usize,
    strides: [usize; 5],
    /// Multi-token plans: the arena offset of the per-token RoPE rows, and the bytes of
    /// split-attention partials per token.
    rope_off: usize,
    part_stride: usize,
    /// Multi-token plans: the capture rows (offset, floats per token).
    capture: Option<(usize, usize)>,
    kv: Vec<(usize, usize)>,
    /// Caches the device holds as half rows (`gpu_kv=f16`): those read only by attention the
    /// half kernels cover (not QSA's), with matrix units for the prefill plans' attention.
    kv_half: Vec<bool>,
    /// Caches the device holds as q8 rows (`gpu_kv=q8`, [`MetalBackend::kv_q8_on`]): those of
    /// whole blocks of 32 not read by QSA (no half rows then).
    kv_q8: Vec<bool>,
    /// Per KV cache: the positions of its device copy's ring (0: a row per position; see
    /// `KvMirror::ring`) and the window its readers attend over.
    ring: Vec<usize>,
    kv_window: Vec<usize>,
    rope_halves: Vec<usize>,
    input2: Option<(usize, usize)>,
    states: Vec<usize>,
    /// Intervention parameters: (hot offset, floats), (cold offset, floats), and the key of the
    /// cold values in the arena.
    params: Option<((usize, usize), (usize, usize))>,
    params_key: AtomicU64,
    /// LoRA updates: the arena offset of their strengths, and where to read them before a step.
    strengths: (usize, Vec<crate::lora::Strength>),
    /// One step at a time (the arena is shared).
    lock: Mutex<()>,
    /// Identifies the slots this plan can use: plans of the same model (one-token, multi-token,
    /// with or without captured features) share a slot, so its device copies of the caches stay
    /// valid when steps alternate between them (one copy, one truncation watermark).
    id: u64,
    /// Weight streaming (see `Graph::units`): the streamer, held weakly (`UnitGate::weak`: a
    /// verification plan a session keeps for its rewind may outlive the model, and must not keep
    /// the reader running while the files are unmapped), the matvecs of streamed weights (by op
    /// index) and the units in op order. None / empty when every weight is resident.
    gate: Option<crate::gpu::decode::WeakGate>,
    streamed: Vec<StreamedMv>,
    experts: Vec<StreamedExperts>,
    units: Vec<PlanUnit>,
    /// Most positions a step may reach (QSA scores: `Op::QsaSelect::cap` blocks).
    max_len: usize,
    pf: Option<PfState>,
    /// Greedy chains (one-token plans of graphs with a device-readable token table).
    chain: Option<ChainDev>,
}
unsafe impl Send for MetalPlan<'_> {}
unsafe impl Sync for MetalPlan<'_> {}

impl Drop for MetalPlan<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.f.void)(self.arena, self.f.s_release);
            (self.f.void)(self.consts, self.f.s_release);
            // Shared spans other plans still use stay resident and wrapped.
            let last: Vec<Id> = self.shared.iter().copied().filter(|&b| self.be.unwrap_shared(b)).collect();
            let gone: Vec<Id> = self
                .indirect
                .iter()
                .copied()
                .filter(|b| !self.shared.contains(b) || last.contains(b))
                .collect();
            if let Some(r) = &self.be.residency
                && !gone.is_empty()
            {
                r.update(&gone, false);
            }
            if let Some(pf) = &self.pf {
                (self.f.void)(pf.stage, self.f.s_release);
                for x in &pf.experts {
                    (self.f.void)(x.tabs[0], self.f.s_release);
                    (self.f.void)(x.tabs[2], self.f.s_release);
                    if x.tabs[1] != x.tabs[0] {
                        (self.f.void)(x.tabs[1], self.f.s_release);
                    }
                }
            }
            for &b in self.owned.iter().chain(&last) {
                (self.f.void)(b, self.f.s_release);
            }
        }
    }
}

/// Positions a sliding layer's ring holds past its window (`KvMirror::ring`): 1024 (as
/// Inkling-2's), at least a step's tokens (`tokens`), so that a step's queries never read a row
/// its own keys overwrote; a cut back of up to this many positions less the step's finds the
/// window's rows still on the device, a longer one copies them again from the host.
/// `OXINFER_KV_RING=N`: N (tests: rings that wrap often), `0`: no rings.
fn ring_slack(tokens: usize) -> usize {
    match std::env::var("OXINFER_KV_RING").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => 0,
        Some(n) => n.max(tokens),
        None => tokens.max(1024),
    }
}

/// Device copies of a session's KV caches.
struct KvMirror {
    k: Id,
    v: Id,
    /// Rows the buffers hold, and how many positions match the host cache (`lo .. synced`, `lo`
    /// 0 but for a ring).
    cap: usize,
    synced: usize,
    /// A sliding layer's ring ([`MetalPlan::ring`]; 0: a row per position): `ring` positions in
    /// buffers of `2 ring` rows once they wrap ([`Self::full`]), position `p` at rows `p % ring`
    /// and `p % ring + ring`, so that the rows of any `ring` consecutive positions are
    /// consecutive from row `p % ring` (the kernels see positions less [`MetalPlan::kv_shift`]).
    /// Until then (`cap` below `2 ring`) a row per position.
    ring: usize,
    lo: usize,
    /// The positions up to which the passes since the last sync may have written (a ring's rows
    /// of the positions before `hi - ring` hold later ones).
    hi: usize,
    /// The host cache's [`crate::model::LayerCache::limit`]: no room past it.
    limit: usize,
    /// Bytes of each buffer.
    bytes: usize,
    /// How it holds its rows: half (`gpu_kv=f16`, [`MetalPlan::kv_half`]), q8 (`gpu_kv=q8`,
    /// [`MetalPlan::kv_q8`]: `crate::kv_q8`'s head rows, the host's layout) or f32.
    fmt: KvFmt,
    /// The head dimension (q8 rows: [`crate::kv_q8::row_bytes`] bytes a head).
    hd: usize,
    /// The queue's residency set, which holds the buffers: bound per submission instead, a
    /// buffer is made resident again by every command buffer, at a cost that grows with its
    /// size (GBs at long contexts: ~7 ms a decode step of Qwen3-8B at 32k positions).
    res: Option<std::sync::Arc<super::Residency>>,
    release: (MsgVoid, Sel),
}

/// A session's device copy of a KV cache as the kernels take it: the key and value buffers and
/// the rows of its ring when it wraps ([`KvMirror::full`], 0 otherwise).
type KvB = (Id, Id, u32);

impl KvMirror {
    /// Whether the copy is a ring that wraps (its `2 ring` rows).
    fn full(&self) -> bool {
        self.ring > 0 && self.cap >= 2 * self.ring
    }

    fn kvb(&self) -> KvB {
        (self.k, self.v, if self.full() { self.ring as u32 } else { 0 })
    }

    /// The runs `(first position, first row, rows)` positions `from .. from + n` take.
    fn runs(&self, from: usize, n: usize) -> impl Iterator<Item = (usize, usize, usize)> {
        crate::gpu::decode::ring_runs(from, from + n, if self.full() { self.ring } else { 0 })
    }

    /// Appends the keys and values of positions `from .. from + n` (of `row` values) to the host
    /// cache `c` (converted to f32 from half rows).
    ///
    /// # Safety
    /// The rows are in the buffers and no pass in flight writes them.
    unsafe fn push_to(&self, f: &Fns, c: &mut crate::model::LayerCache, from: usize, n: usize, row: usize) {
        for (_, r, k) in self.runs(from, n) {
            unsafe { self.push_rows(f, c, r, k, row) };
        }
    }

    /// [`Self::push_to`] of rows `from .. from + n` of the buffers.
    unsafe fn push_rows(&self, f: &Fns, c: &mut crate::model::LayerCache, from: usize, n: usize, row: usize) {
        let r = from * row..(from + n) * row;
        if self.fmt == KvFmt::Q8 {
            // (The rows' bytes as they are: the host's layout.)
            let pb = self.pos_bytes(row);
            let r = from * pb..(from + n) * pb;
            let (k, v) = unsafe {
                (
                    std::slice::from_raw_parts(f.contents(self.k) as *const u8, r.end),
                    std::slice::from_raw_parts(f.contents(self.v) as *const u8, r.end),
                )
            };
            c.push_q8(&k[r.clone()], &v[r], n);
        } else if self.fmt == KvFmt::F16 {
            let (k, v) = unsafe {
                (
                    std::slice::from_raw_parts(f.contents(self.k) as *const half::f16, r.end),
                    std::slice::from_raw_parts(f.contents(self.v) as *const half::f16, r.end),
                )
            };
            c.push_f16(&k[r.clone()], &v[r], n);
        } else {
            let (k, v) = unsafe {
                (
                    std::slice::from_raw_parts(f.contents(self.k) as *const f32, r.end),
                    std::slice::from_raw_parts(f.contents(self.v) as *const f32, r.end),
                )
            };
            c.push(&k[r.clone()], &v[r], n);
        }
    }

    /// Writes the host rows of positions `from` on (`row` values each) into the keys (`v` false)
    /// or values: a ring's twice ([`Self::ring`]).
    ///
    /// # Safety
    /// The buffers hold the rows and no pass in flight uses them.
    unsafe fn store(&self, f: &Fns, v: bool, from: usize, row: usize, src: KvRows) {
        for (p, r, n) in self.runs(from, src.len() / row) {
            let rows = src.range((p - from) * row..(p - from + n) * row);
            unsafe { self.store_rows(f, v, r, row, rows) };
            if self.full() {
                unsafe { self.store_rows(f, v, r + self.ring, row, rows) };
            }
        }
    }

    /// Bytes of a position's rows of `row` values (`row / hd` heads).
    fn pos_bytes(&self, row: usize) -> usize {
        match self.fmt {
            KvFmt::Q8 => row / self.hd * crate::kv_q8::row_bytes(self.hd),
            KvFmt::F16 => row * 2,
            _ => row * 4,
        }
    }

    /// [`Self::store`] into rows `from` on of the buffers.
    unsafe fn store_rows(&self, f: &Fns, v: bool, from: usize, row: usize, src: KvRows) {
        let b = if v { self.v } else { self.k };
        let hd = self.hd;
        match (self.fmt, src) {
            (KvFmt::Q8, KvRows::Q8(src, _)) => unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), f.contents(b).add(from * self.pos_bytes(row)), src.len())
            },
            (KvFmt::Q8, src) => {
                // Quantized as the kernels store them (`kv_put`, `crate::kv_q8::quant_rows`);
                // half rows widened first.
                let wide;
                let src = match src {
                    KvRows::F32(s) => s,
                    KvRows::Half(h) => {
                        let mut o = vec![0f32; h.len()];
                        half::slice::HalfFloatSliceExt::convert_to_f32_slice(h, &mut o);
                        wide = o;
                        &wide[..]
                    }
                    KvRows::Q8(..) => unreachable!(),
                };
                let rb = crate::kv_q8::row_bytes(hd);
                let d = unsafe { std::slice::from_raw_parts_mut(f.contents(b).add(from * self.pos_bytes(row)), src.len() / hd * rb) };
                if src.len() <= 1 << 18 {
                    crate::kv_q8::quant_rows(d, src, hd);
                } else {
                    // (Eight threads, whole head rows each.)
                    let heads = (src.len() / hd).div_ceil(8);
                    std::thread::scope(|sc| {
                        for (o, s) in d.chunks_mut(heads * rb).zip(src.chunks(heads * hd)) {
                            sc.spawn(move || crate::kv_q8::quant_rows(o, s, hd));
                        }
                    });
                }
            }
            (_, KvRows::Q8(src, _)) => {
                // (q8 rows into a copy of another precision: widened, exactly, first.)
                let wide = crate::kv_q8::dequant_rows(src, hd);
                unsafe { self.store_rows(f, v, from, row, KvRows::F32(&wide)) };
            }
            (KvFmt::F16, KvRows::F32(src)) => {
                let d = unsafe { std::slice::from_raw_parts_mut((f.contents(b) as *mut half::f16).add(from * row), src.len()) };
                // Rounded as the kernels store them (`crate::model::round_half`).
                if src.len() <= 1 << 20 {
                    crate::model::round_half(d, src);
                } else {
                    // (Eight threads: about as fast as the memory.)
                    let chunk = src.len().div_ceil(8);
                    std::thread::scope(|sc| {
                        for (o, s) in d.chunks_mut(chunk).zip(src.chunks(chunk)) {
                            sc.spawn(move || crate::model::round_half(o, s));
                        }
                    });
                }
            }
            (KvFmt::F16, KvRows::Half(src)) => unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (f.contents(b) as *mut half::f16).add(from * row), src.len())
            },
            (_, KvRows::F32(src)) => unsafe { super::par_copy((f.contents(b) as *mut f32).add(from * row), src.as_ptr(), src.len()) },
            (_, KvRows::Half(src)) => {
                let d = unsafe { std::slice::from_raw_parts_mut((f.contents(b) as *mut f32).add(from * row), src.len()) };
                half::slice::HalfFloatSliceExt::convert_to_f32_slice(src, d);
            }
        }
    }
}

/// Host rows of a KV cache: f32, or a half cache's, or a q8 cache's (its bytes, and the head
/// dimension: lengths and ranges count values, whole head rows).
#[derive(Clone, Copy)]
enum KvRows<'a> {
    F32(&'a [f32]),
    Half(&'a [half::f16]),
    Q8(&'a [u8], usize),
}

impl<'a> KvRows<'a> {
    fn len(&self) -> usize {
        match self {
            KvRows::F32(s) => s.len(),
            KvRows::Half(s) => s.len(),
            KvRows::Q8(s, hd) => s.len() / crate::kv_q8::row_bytes(*hd) * hd,
        }
    }
    fn range(&self, r: std::ops::Range<usize>) -> KvRows<'a> {
        match *self {
            KvRows::F32(s) => KvRows::F32(&s[r]),
            KvRows::Half(s) => KvRows::Half(&s[r]),
            KvRows::Q8(s, hd) => {
                let rb = crate::kv_q8::row_bytes(hd);
                KvRows::Q8(&s[r.start / hd * rb..r.end / hd * rb], hd)
            }
        }
    }
}

impl Drop for KvMirror {
    fn drop(&mut self) {
        // Pooled buffers stay in the residency set (taken again, they need no new residency
        // request; they leave it when the pool releases them).
        if !self.k.is_null() && !self.v.is_null() {
            kv_pool_put(self.bytes, self.k, self.v, self.release, self.res.clone());
            return;
        }
        for b in [self.k, self.v] {
            if !b.is_null() {
                unsafe { (self.release.0)(b, self.release.1) };
            }
        }
    }
}

/// Device KV copies of dropped sessions kept for the next ones (a new session would otherwise
/// allocate fresh buffers, which the GPU then faults in on first write): (bytes, key buffer,
/// value buffer, the residency set they are still in), at most [`KV_POOL_BYTES`] in all, the
/// oldest released first. Taking them back out of a residency set and adding them again cost
/// ~20 us a buffer (a commit and a residency request each): 0.6-0.8 ms before every prompt of
/// Llama-3.2-1B.
type PoolRes = Option<std::sync::Arc<crate::metal::Residency>>;
struct KvPool(Vec<(usize, usize, usize, PoolRes)>);
static KV_POOL: std::sync::Mutex<KvPool> = std::sync::Mutex::new(KvPool(Vec::new()));
/// Bytes of device KV buffers [`KV_POOL`] keeps at most (less on phones).
const KV_POOL_BYTES: usize = if cfg!(target_os = "ios") { 1 << 28 } else { 1 << 30 };

fn kv_pool_put(cap_bytes: usize, k: Id, v: Id, release: (MsgVoid, Sel), res: PoolRes) {
    let mut p = KV_POOL.lock().unwrap_or_else(|e| e.into_inner());
    p.0.push((cap_bytes, k as usize, v as usize, res));
    let mut total: usize = p.0.iter().map(|e| 2 * e.0).sum();
    while total > KV_POOL_BYTES && !p.0.is_empty() {
        let (b, k, v, res) = p.0.remove(0);
        total -= 2 * b;
        if let Some(r) = res {
            r.update(&[k as Id, v as Id], false);
        }
        unsafe {
            (release.0)(k as Id, release.1);
            (release.0)(v as Id, release.1);
        }
    }
}

/// A pair of pooled KV buffers of exactly `bytes` each, and whether they are in `res` already.
fn kv_pool_take(bytes: usize, res: Option<&std::sync::Arc<crate::metal::Residency>>) -> Option<(Id, Id, bool)> {
    let mut p = KV_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let i = p.0.iter().rposition(|e| e.0 == bytes)?;
    let (_, k, v, had) = p.0.remove(i);
    let resident = match (had, res) {
        (Some(a), Some(b)) if std::sync::Arc::ptr_eq(&a, b) => true,
        (Some(a), _) => {
            // (Another residency set's: they leave it.)
            a.update(&[k as Id, v as Id], false);
            false
        }
        (None, _) => false,
    };
    Some((k as Id, v as Id, resident))
}

/// `EmP` of the shader (`dec_embed`): a token table the device reads.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EmbP {
    q: u64,
    s: u64,
    o: u64,
    n: u32,
    tok: u32,
    out: u32,
    rb: u32,
    scale: f32,
    group: u32,
    bits: u32,
    kind: u32,
}

/// `AmP` of the shader (`dec_amax_part`, `dec_amax_fin`).
#[repr(C)]
#[derive(Clone, Copy)]
struct AmP {
    n: u32,
    x: u32,
    part: u32,
    tok: u32,
}

/// What a one-token plan needs for greedy chains ([`MetalPlan::greedy`]).
struct ChainDev {
    embed: Id,
    amax_part: Id,
    amax_fin: Id,
    copy: Id,
    /// The input rows' tables (the input, then the second input if any; `tok` set per pass).
    emb: Vec<EmbP>,
    /// Arena float offsets of the two token slots and of the argmax's partials.
    tok: usize,
    part: usize,
    /// When sampling fits, arena word offsets of the repetition bit set and
    /// two penalized logit rows (the host may need the previous row).
    sampling: Option<(usize, usize)>,
    /// The logits: arena float offset, count.
    logits: (usize, usize),
    /// Second and third copies of the recurrent states: a chain's passes go round the host's
    /// and these two (pass k reads copy k % 3 and writes the next), so that when a pass fails
    /// the copy it read, the kept passes' states, is whole: the pass queued after it wrote
    /// the third.
    alt: Vec<Id>,
    alt2: Vec<Id>,
    /// A plan with captured values ([`Graph::capture`]): the arena byte offset of two copies of
    /// them, pass k's in copy k % 2 ([`MetalPlan::greedy_capture`]: the host reads pass k's
    /// while pass k + 1, which writes the plan's own capture rows, may already run).
    cap: Option<usize>,
}

/// A sampled chain's two kernels. They use the same reductions as Inkling-2,
/// with the logits left as the model produced them (no extra softcap).
#[derive(Clone, Copy)]
struct ChainSample<'a> {
    ds: &'a crate::sampler::DeviceSampling,
    pick: sampling::SampPick,
    reduce: Id,
    choose: Id,
    seen: u32,
    rows: usize,
}

impl<'a> ChainSample<'a> {
    fn new(be: &MetalBackend, ch: &ChainDev, ds: &'a crate::sampler::DeviceSampling) -> Option<Self> {
        let vocab = ch.logits.1;
        let (seen, rows) = ch.sampling?;
        let pick = sampling::SampPick {
            uni: ch.tok + 2,
            fl: ch.tok + 4,
            ..sampling::SampPick::new(ds, vocab)
        };
        if !ds.temperature.is_finite()
            || !ds.repetition_penalty.is_finite()
            || ds.repetition_penalty <= 0.0
            || !pick.inv_t.is_finite()
            || !ds.top_p.is_finite()
            || !ds.min_p.is_finite()
        {
            return None;
        }
        let name = if pick.inv_t == 0.0 {
            "ink_amax"
        } else if pick.cut.is_some() {
            "ink_fsamp"
        } else {
            "ink_samp"
        };
        let reduce = be.named_pipeline("ink_softcap")?;
        let choose = be.named_pipeline(name)?;
        if be.max_threads(reduce) < 256 || (pick.inv_t > 0.0 && be.max_threads(choose) < 1024) {
            return None;
        }
        let seen = if ds.penalized() { seen as u32 } else { u32::MAX };
        Some(Self {
            ds,
            pick,
            reduce,
            choose,
            seen,
            rows,
        })
    }

    /// SAFETY: no pass is using the plan's arena.
    unsafe fn reset_seen(self, base: *mut u8, vocab: usize, ds: &crate::sampler::DeviceSampling) {
        if ds.penalized() {
            // SAFETY: `ChainDev::sampling` reserves this many u32s in the arena.
            let words = unsafe { std::slice::from_raw_parts_mut((base as *mut u32).add(self.seen as usize), vocab.div_ceil(32)) };
            sampling::fill_seen(words, ds);
        }
    }

    fn encode(self, e: &FastEnc, arena: Id, ch: &ChainDev, k: usize, host: bool) {
        let (x, vocab) = ch.logits;
        let slot = k % 2;
        let out = self.rows + slot * vocab;
        let pick = sampling::SampPick {
            uni: self.pick.uni + slot,
            fl: self.pick.fl + slot,
            ..self.pick
        };
        let p = sampling::CapP {
            v: vocab as u32,
            u: vocab as u32,
            x: x as u32,
            out: out as u32,
            am: if host { 0 } else { ch.part as u32 },
            inv_t: pick.inv_t,
            seen: self.seen,
            pen: pick.pen,
            ..Default::default()
        };
        e.pipe(self.reduce);
        e.buf(arena, 0, 0);
        e.bytes(&p, 1);
        e.dispatch((vocab.div_ceil(256), 1), 256);
        if host {
            return;
        }
        e.barrier();
        e.pipe(self.choose);
        e.buf(arena, 0, 0);
        e.bytes(&pick.params(vocab, ch.part, ch.tok + slot, out, self.seen, 2048), 1);
        e.dispatch((1, 1), e.fit(1024, 32));
    }

    /// SAFETY: pass k has completed. The other pass in flight uses the other slot.
    unsafe fn fallback(self, base: *mut u8, vocab: usize, k: usize, host: bool) -> Option<u32> {
        let slot = k % 2;
        if self.pick.cut.is_none() || (!host && unsafe { *(base as *const u32).add(self.pick.fl + slot) == 0 }) {
            return None;
        }
        // SAFETY: both paths leave the same uniform and all `vocab`
        // penalized logits available in this slot.
        unsafe {
            let a = base as *const f32;
            let row = std::slice::from_raw_parts(a.add(self.rows + slot * vocab), vocab);
            Some(self.ds.pick(row, *a.add(self.pick.uni + slot)))
        }
    }
}

/// Positions of KV room a chain makes ahead of its passes (more as it grows).
const CHAIN_ROOM: usize = 256;

struct MetalSlot {
    plan: u64,
    kv: Vec<KvMirror>,
    /// The recurrent states wrapped in place: (address, length, buffer).
    states: Vec<(usize, usize, Option<Buf>)>,
    /// The session's second set of them ([`crate::gpu::decode::SpareStates`]), wrapped as
    /// `states`: a step that writes the new states aside reads one set and writes the other,
    /// and the two change places at each such step ([`MetalPlan::wrap_states`]).
    spare: Vec<(usize, usize, Option<Buf>)>,
    /// A pass of the session failed once the device had started on it ([`slot_take_failed`]).
    failed: bool,
    release: (MsgVoid, Sel),
}

impl Drop for MetalSlot {
    fn drop(&mut self) {
        for (_, _, b) in self.states.iter().chain(&self.spare) {
            if let Some(b) = b {
                unsafe { (self.release.0)(b.id, self.release.1) };
            }
        }
    }
}

/// Whether the last pass of the session's slot failed once the device had started on it (a
/// command buffer in error: out of memory, a timeout, a device fault), and forgets it. The
/// recurrent states, which the device updates in place, may then hold a part of the pass: the
/// caller goes back to states it knows ([`crate::qwen::QwenSession::recover`]). The KV caches
/// are as before the pass (the rows a completed part appended are cut back).
pub(crate) fn slot_take_failed(s: &mut (dyn std::any::Any + Send + Sync)) -> bool {
    s.downcast_mut::<MetalSlot>().is_some_and(|m| std::mem::take(&mut m.failed)) || super::lamq::slot_take_failed(s)
}

/// A step of rows failed once the device had started on it: every row's slot is told (their
/// host caches get their rows only after a step that completed).
fn rows_failed(slots: &[*mut MetalSlot]) {
    for &m in slots {
        // SAFETY: the rows' slots are distinct and live for the step (`step_rows_impl`).
        unsafe { (*m).failed = true };
    }
}

/// Bytes of the device KV copies a session's slot holds (None: not a Metal decode slot).
pub(crate) fn slot_bytes(s: &(dyn std::any::Any + Send + Sync)) -> Option<usize> {
    s.downcast_ref::<MetalSlot>().map(|m| m.kv.iter().map(|k| 2 * k.bytes).sum())
}

unsafe impl Send for MetalSlot {}
unsafe impl Sync for MetalSlot {}

/// The slot layout of a graph: its KV caches' and recurrent states' shapes, and the weights they
/// belong to (the address of the graph's first weight), so that only plans of one model share
/// slots.
fn layout_id(g: &Graph) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    g.kv.hash(&mut h);
    g.states.hash(&mut h);
    if let Some(k) = g.layout_key {
        k.hash(&mut h);
        return h.finish() | 1;
    }
    g.ops
        .iter()
        .find_map(|op| match op {
            // A streamed weight has no device state of its own: its memory identifies it.
            Op::Linear { w, dev, n_out, n_in, .. } if crate::gpu::decode::is_streamed(dev) => {
                MvWeight::streamed(w, *n_out, *n_in).map(|(_, a)| a[0])
            }
            Op::Linear { dev, .. } => Some(*dev as *const DeviceWeight as usize),
            _ => None,
        })
        .hash(&mut h);
    h.finish() | 1
}

/// What an op reads and writes, for barrier placement: (resource, start, end) in floats, where a
/// resource is an activation buffer or (`KV_RES + i`) a KV cache.
type Range = (usize, usize, usize);
const KV_RES: usize = 1 << 20;

fn overlaps(a: &[Range], b: &[Range]) -> bool {
    a.iter().any(|x| b.iter().any(|y| x.0 == y.0 && x.1 < y.2 && y.1 < x.2))
}

impl MetalBackend {
    pub(crate) fn build_plan(&self, g: &Graph) -> Option<MetalPlan<'_>> {
        self.build_plan_t(g, 1, false)
    }

    /// Compiles `g` for steps of up to `tokens` tokens (1: the single-token plan). A multi-token
    /// plan keeps `tokens` rows of every activation buffer, runs the matvecs with the multi-token
    /// kernels (weights read once for all the tokens) and the other ops over every token, each
    /// computed exactly as a single-token step would (same kernels, same reduction orders).
    ///
    /// With `fast` ("fast verification"), the matvecs of a multi-token plan run on batched
    /// matrix kernels (`fv_*`, simdgroup MMAs over all the tokens) where the format has one: the
    /// weights are read once at little more than one token's cost, but the sums are taken in
    /// another order, so the results differ from single-token steps in rounding.
    pub(crate) fn build_plan_t(&self, g: &Graph, tokens: usize, fast: bool) -> Option<MetalPlan<'_>> {
        self.build_plan_mode(g, tokens, fast, false)
    }

    /// A prefill plan: `g` compiled for chunks of up to `tokens` tokens (rounded up to whole
    /// 128-row GEMM tiles) with the activations kept on the device for the whole pass. The
    /// matvecs become matrix-unit GEMMs (half inputs, as `Backend::matmul`; tiny or odd shapes keep
    /// the multi-token matvecs, 16 tokens at a time), the routed experts grouped GEMMs over each
    /// expert's tokens (the step reads the routing back before each MoE layer), the Gated DeltaNet
    /// rule and the attention the prefill kernels (`pf_gdn_rule`, `pfa_D_G`); the other ops run
    /// as in a multi-token plan. Results differ from one-token steps in rounding.
    pub(crate) fn build_plan_pf(&self, g: &Graph, tokens: usize) -> Option<MetalPlan<'_>> {
        self.build_plan_mode(g, tokens, false, true)
    }

    /// The pair GEMM pipelines (`mma_pair_pipes`) of a gate / up pair stored in one format,
    /// neither affine.
    fn pair_gemm(
        &self,
        w: &WeightRef,
        dev: &DeviceWeight,
        w2: &(WeightRef, &DeviceWeight),
        n_out: usize,
        n_in: usize,
    ) -> Option<[(Id, usize); 3]> {
        let (m1, m2) = (dev.downcast_ref::<MetalWeight>()?, w2.1.downcast_ref::<MetalWeight>()?);
        if m1.offsets.is_some() || m2.offsets.is_some() || MvFmt::of(w)? != MvFmt::of(&w2.0)? {
            return None;
        }
        self.mma_pair_pipes(w, n_out, n_in)
    }

    /// The routed experts' kernel of `fmt` and `part` ([`xname`]) with its rows and threads a
    /// threadgroup: a row on 32 threads off tiled copies; on them the geometry `geo`, or
    /// (None) [`xt_geo`]'s where the device takes its threads of the kernel, else the widest
    /// of [`XT_GEOS`] it takes (the same rows' sums over fewer SIMD-groups: in another
    /// order). None where it takes none.
    fn expert_kernel(&self, fmt: MvFmt, q: (u32, u32), part: &str, geo: Option<(usize, usize)>) -> Option<(Id, (usize, usize))> {
        if q.0 & super::GG_TILED == 0 {
            return Some((self.named_pipeline(&xname(fmt, q, part, (1, 1)))?, (1, 32)));
        }
        let take = |geo: (usize, usize)| {
            let p = self.named_pipeline(&xname(fmt, q, part, geo))?;
            (self.max_threads(p) >= 32 * geo.1).then_some((p, (geo.0, 32 * geo.1)))
        };
        if let Some(geo) = geo {
            return take(geo);
        }
        let first = xt_geo(part);
        take(first).or_else(|| {
            let mut rest: Vec<(usize, usize)> = XT_GEOS.iter().copied().filter(|g| g.1 < first.1).collect();
            rest.sort_by_key(|g| (std::cmp::Reverse(g.1), g.0 != first.0));
            rest.into_iter().find_map(take)
        })
    }

    /// The split pair kernel of `fmt` for rows of `n_in` inputs and its threads (see
    /// [`split_pair_threads`]), where it applies and the device takes them.
    fn split_pair_pipe(&self, fmt: MvFmt, n_in: usize) -> Option<(Id, usize)> {
        let t = split_pair_threads(fmt, n_in)?;
        let p = self.named_pipeline(&format!("mvx_{}_pairs", fmt.name()))?;
        (self.max_threads(p) >= t).then_some((p, t))
    }

    /// Two 512-column rows to a SIMD-group, four SIMD-groups to a threadgroup.
    fn short_sum_pipe(&self, fmt: MvFmt, batched: bool) -> Option<Id> {
        let part = if batched { "bsum16" } else { "sum16" };
        let p = self.named_pipeline(&format!("mvx_{}_{part}", fmt.name()))?;
        (self.max_threads(p) >= 128).then_some(p)
    }

    fn build_plan_mode(&self, g: &Graph, tokens: usize, fast: bool, pf: bool) -> Option<MetalPlan<'_>> {
        let plan = self.build_plan_inner(g, tokens, fast, pf);
        // The checkpoint's experts the plan made tiled copies of (`expert_tables`), given back
        // now that the build no longer wraps and releases buffers.
        crate::safetensors::release_queued();
        plan
    }

    fn build_plan_inner(&self, g: &Graph, tokens: usize, fast: bool, pf: bool) -> Option<MetalPlan<'_>> {
        // (Whether multi-token matvecs may take the SIMD-group matrices: once.)
        if tokens > 1 {
            mma_chains(self);
        }
        let f = Fns::new(self);
        let mt = tokens > 1 || pf;
        let fast = fast && mt && !pf && fast_kernels();
        if pf && (self.mma().is_none() || g.gate.is_some()) {
            return None;
        }
        let tt = match MVK_TOKENS.iter().find(|&&t| t >= tokens) {
            _ if pf => PF_MV_TOKENS,
            Some(&t) => t,
            None if !mt => 1,
            None => return None,
        };
        // The fast kernels read whole 8-token tiles of x: keep that many rows; prefill GEMMs
        // whole 128-row tiles.
        let tokens = if pf {
            tokens.next_multiple_of(super::MMA_TM)
        } else if fast {
            tokens.next_multiple_of(8)
        } else {
            tokens
        };
        // Activation arena: every buffer 256-byte aligned; in a multi-token plan, `tokens` rows of
        // `tsz` floats (256-byte aligned too).
        let mut tsz: Vec<usize> = g.bufs.iter().map(|&n| if mt { n.next_multiple_of(64) } else { n }).collect();
        // Multi-token plans: QSA score rows (`Op::QsaSelect::cap` floats each, 256 KB) take a
        // region of QSA_SCORE_BYTES used as a ring of rows as long as the step's longest one
        // (see `MOp::QsaScore`), rather than a full row per token (512 MB at 2048 tokens).
        if mt {
            for op in &g.ops {
                if let Op::QsaSelect { scores, cap, .. } = *op {
                    let per = (QSA_SCORE_BYTES / 4 / tokens)
                        .max(cap.next_multiple_of(64).div_ceil(tokens))
                        .next_multiple_of(64);
                    tsz[scores.buf] = tsz[scores.buf].min(per);
                }
            }
        }
        let mut boff = Vec::with_capacity(g.bufs.len());
        let mut total = 0usize;
        for &n in &tsz {
            boff.push(total);
            total += (n * tokens * 4).next_multiple_of(256);
        }
        let byte = |v: View| boff[v.buf] + v.off * 4;
        // The token stride of a view's buffer, in floats.
        let ts = |v: View| tsz[v.buf];
        // Multi-token plans: the per-token RoPE rows, table after table.
        let rope_off = total;
        total += (tokens * 2 * g.rope_halves.iter().sum::<usize>() * 4).next_multiple_of(256);
        let rope_table = |r: usize| rope_off + tokens * 2 * g.rope_halves[..r].iter().sum::<usize>() * 4;
        // The LoRA strengths (`Graph::strengths`), written before every step.
        let str_off = total;
        total += (g.strengths.len().max(1) * 4).next_multiple_of(256);
        // Prefill plans: the GEMM scratch (half rows, their scales, outputs before an add or a
        // pair's activation).
        let (mut pf_xh, mut pf_rs, mut pf_tmp, mut pf_tmp_n, mut pf_rt, mut pf_split) = (0, 0, 0, 0, 0, 0);
        if pf {
            let (mut ni, mut no) = (0, 0);
            for op in &g.ops {
                if let Op::Linear { n_out, n_in, .. } = *op {
                    ni = ni.max(n_in);
                    no = no.max(n_out);
                }
            }
            pf_xh = total;
            total += (tokens * ni * 2).next_multiple_of(256);
            pf_rs = total;
            total += (tokens * 4).next_multiple_of(256);
            pf_tmp = total;
            pf_tmp_n = no;
            total += (2 * tokens * no * 4).next_multiple_of(256);
            // The routers' logits: a region of their own (`PF_RES + 3`), so that routing runs
            // beside the GEMMs that use `pf_tmp`.
            let ne = g
                .ops
                .iter()
                .map(|op| if let Op::Route { n_exp, .. } = *op { n_exp } else { 0 })
                .max()
                .unwrap_or(0);
            pf_rt = total;
            total += (tokens * ne * 4).next_multiple_of(256);
            // Split-K parts (two GEMMs' worth: a gate / up pair runs side by side).
            if self.mma.as_ref().is_some_and(|m| !m.units) && pf_split_on() {
                pf_split = total;
                total += 2 * PF_SPLIT_FLOATS * 4;
            }
        }
        // Prefill plans: the chunked Mamba-2 scan's per-chunk states (`MOp::Mamba2::ssd`), one
        // layer's at a time.
        let mut pf_ssd_off = None;
        if pf && pf_ssd() {
            let n = g
                .ops
                .iter()
                .map(|op| match op {
                    Op::Mamba2(m) if ssd_shape(m) => m.nh * m.hd * m.ns,
                    _ => 0,
                })
                .max()
                .unwrap_or(0);
            if n > 0 {
                pf_ssd_off = Some(total);
                total += (tokens.div_ceil(SSD_L) * n * 4).next_multiple_of(256);
            }
        }
        // The view whose half rows the scratch holds, and the routed experts.
        // Matrix-unit attention (`pfm_*`): a cache written by one QkRope of the plan and read by
        // plain Attends only gets a slot of half key and value rows (by position, up to
        // PF_KVH_PAST before the chunk), which the QkRope fills for the chunk and `pf_kv_half` for
        // the positions before; caches whose lives (first write to last read) do not overlap
        // share a slot. (arena offset of the keys, of the values, positions) per cache.
        // Caches held as half rows (`gpu_kv=f16`): every plan of the model decides alike (the
        // graph's ops, the device), so they share the slot's copies.
        // Caches held as q8 rows (`gpu_kv=q8`, [`MetalBackend::kv_q8_on`]): those of whole blocks
        // of 32 not read by QSA; those then hold no half rows.
        let kv_q8: Vec<bool> = {
            let on = self.kv_q8_on();
            let mut h: Vec<bool> = g.kv.iter().map(|&(_, hd)| on && crate::kv_q8::fits(hd)).collect();
            for op in &g.ops {
                if let Op::QsaKey { kv, .. } | Op::QsaSelect { kv, .. } | Op::AttendSel { kv, .. } = *op {
                    h[kv] = false;
                }
            }
            h
        };
        let kv_half: Vec<bool> = {
            let on = self.kv_half_on();
            let mut h: Vec<bool> = kv_q8.iter().map(|&q| on && !q).collect();
            for op in &g.ops {
                if let Op::QsaKey { kv, .. } | Op::QsaSelect { kv, .. } | Op::AttendSel { kv, .. } = *op {
                    h[kv] = false;
                }
            }
            h
        };
        let mut kvh: Vec<Option<(usize, usize, usize)>> = vec![None; g.kv.len()];
        let mut kvh_window: Vec<usize> = vec![0; g.kv.len()];
        let mut kvh_slot: Vec<usize> = vec![0; g.kv.len()];
        if pf && pf_flash() && pf_mma_attn() && self.mma().is_some_and(|m| m.units) {
            // (first writer, writers, last reader, ok) per cache, and the widest window (0: none).
            let mut life: Vec<(usize, usize, usize, bool)> = vec![(usize::MAX, 0, 0, true); g.kv.len()];
            let mut full = vec![false; g.kv.len()];
            for (i, op) in g.ops.iter().enumerate() {
                match *op {
                    Op::QkRope { kv, nkv, .. } if nkv > 0 => {
                        let l = &mut life[kv];
                        l.0 = l.0.min(i);
                        l.1 += 1;
                    }
                    Op::Attend {
                        kv,
                        block,
                        hd,
                        nh,
                        nkv,
                        window,
                        scale,
                        ..
                    } => {
                        // (Precise heads of 512 keep `pffs_512`: no f32 `pfmq_512` fits.)
                        life[kv].3 &= !(hd == 512 && pf_precise_scores(scale, hd));
                        match window {
                            Some(w) => kvh_window[kv] = kvh_window[kv].max(w),
                            None => full[kv] = true,
                        }
                        let l = &mut life[kv];
                        l.2 = i;
                        l.3 &= block.is_none() && matches!(hd, 64 | 128 | 256 | 512) && nkv > 0 && nh.is_multiple_of(nkv);
                    }
                    Op::QsaKey { kv, .. } | Op::QsaSelect { kv, .. } | Op::AttendSel { kv, .. } => life[kv].3 = false,
                    _ => {}
                }
            }
            // Slots: (last reader, bytes).
            let mut slots: Vec<(usize, usize)> = Vec::new();
            let mut order: Vec<usize> = (0..g.kv.len())
                .filter(|&k| life[k].1 == 1 && life[k].3 && life[k].2 > life[k].0 && !kv_half[k] && !kv_q8[k])
                .collect();
            order.sort_by_key(|&k| life[k].0);
            let mut assigned: Vec<Option<usize>> = vec![None; g.kv.len()];
            let rows = tokens + PF_KVH_PAST;
            for k in order {
                if full[k] {
                    kvh_window[k] = 0;
                }
                let bytes = (rows * g.kv[k].0 * g.kv[k].1 * 2).next_multiple_of(256);
                let s = match slots.iter().position(|sl| sl.0 < life[k].0) {
                    Some(s) => s,
                    None => {
                        slots.push((0, 0));
                        slots.len() - 1
                    }
                };
                slots[s].0 = life[k].2;
                slots[s].1 = slots[s].1.max(bytes);
                assigned[k] = Some(s);
            }
            let mut at = Vec::with_capacity(slots.len());
            for sl in &slots {
                at.push(total);
                total += 2 * sl.1;
            }
            for k in 0..g.kv.len() {
                if let Some(s) = assigned[k] {
                    kvh[k] = Some((at[s], at[s] + slots[s].1, rows));
                    kvh_slot[k] = s;
                }
            }
        }
        let mut xh_of: Option<(usize, usize, usize)> = None;
        // Prefill plans: the reads of each op's group (its first compiled op), and the f32 rows
        // the fused half conversions write (their op).
        let mut group_reads: Vec<(usize, Vec<Range>)> = Vec::new();
        let mut fused_rows: Vec<(usize, Range)> = Vec::new();
        // Prefill plans: each graph op's compiled ops (start, end) with what they read and write,
        // for the schedule below.
        let mut pf_groups: Vec<PfGroup> = Vec::new();
        let mut pf_experts: Vec<PfExperts> = Vec::new();
        // Constants: every vector 64-byte aligned.
        let mut consts: Vec<f32> = Vec::new();
        let mut cst = |v: &[f32]| -> usize {
            consts.resize(consts.len().next_multiple_of(16), 0.0);
            let o = consts.len() * 4;
            consts.extend_from_slice(v);
            o
        };
        let mut ops: Vec<MOp> = Vec::new();
        let mut part_floats = 0usize;
        let mut owned: Vec<Id> = Vec::new();
        let mut shared: Vec<Id> = Vec::new();
        let mut indirect: Vec<Id> = Vec::new();
        let mut head_from = usize::MAX;
        let (mut rd, mut wr): (Vec<Range>, Vec<Range>) = (Vec::new(), Vec::new());
        // The reads and writes of the last QkRope emitted (folded into the Attn after it).
        let mut last_qk: Option<(Vec<Range>, Vec<Range>)> = None;
        // Prefill and multi-token decode plans: every op covers all the token rows of the views
        // it touches (a step's rows, the same columns of each), so a view within one row stands
        // for its columns (views on disjoint columns of the same rows do not overlap, e.g. the
        // query, key and value GEMMs' outputs); a wider one for the buffer. (Multi-token decode
        // plans: M3 Ultra, Qwen4-35B-A3B UD-Q4_K_M's 8-row plan 652 -> 511 barriers.)
        let cols = (pf && pf_cols()) || (mt && dec_cols());
        let rng = |v: View, n: usize| {
            if cols {
                if v.off + n <= tsz[v.buf] {
                    (v.buf, v.off, v.off + n)
                } else {
                    (v.buf, 0, usize::MAX)
                }
            } else {
                (v.buf, v.off, v.off + n + (tokens - 1) * tsz[v.buf])
            }
        };
        // Streaming: the first compiled op of each graph op, and the matvecs of streamed weights.
        let mut op_mop: Vec<usize> = vec![0; g.ops.len()];
        let mut streamed: Vec<StreamedMv> = Vec::new();
        let mut experts: Vec<StreamedExperts> = Vec::new();
        let mut max_len = usize::MAX;
        // Whether prefill plans fuse a norm with the half rows of the GEMM after it
        // (`pf_norm_half`, which sums in another order than the norm alone). Not in a graph
        // with quantized MLP inputs (Muse Glimmer's NVFP4 form): a plan that copies residuals
        // out for a drafter has a copy between some of those norms and their GEMMs and
        // cannot fuse them, a rounding apart from the plan that can, and behind 104
        // quantizers that was another reply with a drafter than without (the released
        // weights on an M3 Ultra: parted at token 29 of 256; the same 256 since). The
        // unfused norms cost a 11069-token prompt nothing measurable.
        let quantized = g.ops.iter().any(|o| {
            matches!(
                o,
                Op::Ew {
                    kind: crate::gpu::decode::Ew::Nvfp4Act { .. },
                    ..
                }
            )
        });
        let pf_norm_half = || pf_norm_half() && !quantized;
        // Prefill plans: Gemma 4's MoE layer tails (see `pf_moe_tails`).
        let tails = if pf && pf_norm_half() && pf_moe_tail() {
            pf_moe_tails(g)
        } else {
            Vec::new()
        };
        // Prefill plans: norms of a residual absorbed by the AddNorm that makes it.
        let absorb = if pf && pf_norm_half() && pf_absorb() {
            pf_norm_absorb(g)
        } else {
            Vec::new()
        };
        let tail_skip = |i: usize| tails.iter().any(|t| t.norms.contains(&i)) || absorb.iter().any(|a| a.1.contains(&i));
        // One-token plans: norms added into the next AddNorm's y, computed by it.
        let pre_norm = if mt || std::env::var("OXINFER_DEC_NORM_PRE").is_ok_and(|v| v == "0") {
            vec![None; g.ops.len()]
        } else {
            dec_norm_pre(g)
        };
        // Decode plans: norms after an AddNorm taken by it.
        let norm_after = if pf { vec![false; g.ops.len()] } else { dec_norm_after(g) };
        // Decode plans (but fast verification's): GLUs taken by the matvec before them.
        let glu_mv = if pf || fast { vec![false; g.ops.len()] } else { dec_glu_after(g) };
        // Decode plans: hyper-connection reads in one kernel.
        let hc_up = if pf { vec![0u8; g.ops.len()] } else { dec_hc_up(g) };
        // Each stream has independent token strides. In prefill, too, we can update
        // the residual and produce its normalized values before the next projection.
        let hc_post = dec_hc_post_norm(g);
        // Decode plans (but fast verification's): MoE blocks in three stages (and the order to
        // compile the ops in).
        let (moe, order) = if pf || fast {
            (vec![0u8; g.ops.len()], (0..g.ops.len()).collect())
        } else {
            dec_moe_fuse(g, mt)
        };
        // The routing a marked Route left to its experts: (logits, experts, k).
        let mut moe_route: Option<(View, usize, usize)> = None;
        // Multi-token decode plans (not fast verification's): conditional barriers between
        // K-quant matvecs, and whether the last op emitted was one.
        let kbar = if mt && !pf && !fast { dec_kbar() } else { 0 };
        let mut last_kmv = false;
        for &i in &order {
            let op = &g.ops[i];
            op_mop[i] = ops.len();
            if tail_skip(i) {
                // (Computed by the layer's `MOp::PfMoeTail`.)
                continue;
            }
            if pre_norm.contains(&Some(i)) || glu_mv[i] || hc_up[i] == 2 || hc_post[i] == 2 || norm_after[i] {
                // (Computed by the next op, `dec_norm_add_norm`, a GLU by the matvec before, or
                // a hyper-connection read's up projection and read by `mvh_*`.)
                continue;
            }
            let mut smv: Option<([usize; 3], Option<[usize; 3]>)> = None;
            let mut sxp: Option<StreamedExperts> = None;
            if i == g.head_from {
                // The head starts after a barrier, so skipping it leaves no dangling dependency.
                ops.push(MOp::Barrier);
                rd.clear();
                wr.clear();
                head_from = ops.len();
            }
            let mut emit: Vec<MOp> = Vec::new();
            // The view whose half rows this op leaves in the GEMM scratch (fused conversions),
            // and the f32 rows it writes as well (dropped below when nothing reads them).
            let mut xh_next: Option<(usize, usize, usize)> = None;
            let mut fused_out: Option<Range> = None;
            let (r, w): (Vec<Range>, Vec<Range>) = match *op {
                Op::BlockConv {
                    x,
                    k,
                    out,
                    base,
                    n,
                    taps,
                    group,
                } => {
                    if taps == 0 || group == 0 || !n.is_multiple_of(group) || base.len() != taps * n || x.buf == out.buf {
                        return None;
                    }
                    emit.push(MOp::BlockConv {
                        pipe: self.named_pipeline("dec_block_conv")?,
                        x: byte(x),
                        k: byte(k),
                        base: cst(base),
                        out: byte(out),
                        p: [n as u32, taps as u32, group as u32, 0],
                        ts: [ts(x) as u32, ts(k) as u32, ts(out) as u32, 0],
                    });
                    (vec![rng(x, n), rng(k, taps * n / group)], vec![rng(out, n)])
                }
                Op::Ew { a, .. } if hc_up[i] == 1 => {
                    // The hyper-connection read (`dec_hc_up`): the SiLU, the up projection and
                    // the read in `mvh_*`.
                    let (
                        Some(&Op::Linear {
                            ref w, dev, n_out, n_in, ..
                        }),
                        Some(&Op::HcPre { xn, out, n, hc, .. }),
                    ) = (g.ops.get(i + 1), g.ops.get(i + 2))
                    else {
                        return None;
                    };
                    let mw = MvWeight::new(w, dev, n_out, n_in)?;
                    // The Q8_0 matrix kernel reads eight outputs per
                    // threadgroup, four streams each. Keep the existing
                    // per-token dispatch for other shapes and devices.
                    let t =
                        if mt && (n_in, hc, n) == (256, 4, 2048) && mw.fmt == MvFmt::Gguf(GgmlType::Q8_0) && mma_ok() && mma_fmt_on(mw.fmt)
                        {
                            self.named_pipeline("mvh_Q8_0_8m").filter(|&p| self.guard.limit(p) >= 128).map(|p| {
                                let pipes = MvkPipe::Exact([(p, 32, 128); MVK_CLASSES.len()]);
                                (pipes, ts(a) as u32, ts(out) as u32, ts(xn) as u32)
                            })
                        } else {
                            None
                        };
                    emit.push(MOp::Mv {
                        pipe: self.named_pipeline(&format!("mvh_{}_{}", mw.fmt.name(), 32 / hc))?,
                        nr: 4 * hc,
                        ks: 4,
                        w: mw,
                        w2: None,
                        x: byte(a),
                        y: byte(out),
                        mode: MvMode::Store,
                        gate: byte(xn),
                        t,
                        each: if mt { (ts(a) * 4, ts(out) * 4, ts(xn) * 4) } else { (0, 0, 0) },
                    });
                    (vec![rng(a, n_in), rng(xn, hc * n)], vec![rng(out, n)])
                }
                Op::HcPost { x, y, inj, n, hc } if hc_post[i] == 1 => {
                    // The write and the next read's norms (`dec_hc_post_norm`).
                    let mut wts = Vec::with_capacity(hc * n);
                    let (mut out, mut eps) = (x, 0.0);
                    for s in 0..hc {
                        let Op::Norm {
                            w: Some(w),
                            out: o,
                            eps: e,
                            ..
                        } = &g.ops[i + 1 + s]
                        else {
                            return None;
                        };
                        if s == 0 {
                            (out, eps) = (*o, *e);
                        }
                        wts.extend_from_slice(w);
                    }
                    emit.push(MOp::HcPostNorm {
                        pipe: self.named_pipeline("dec_hc_post_norm")?,
                        x: byte(x),
                        y: byte(y),
                        inj: byte(inj),
                        out: byte(out),
                        w: cst(&wts),
                        p: NormParams {
                            n: n as u32,
                            eps,
                            has_w: 1,
                            add: 0,
                            x_stride: n as u32,
                            o_stride: n as u32,
                            pre: 1.0,
                            _p: n as u32,
                        },
                        hp: [5.0, n as f32, 1.0 / hc as f32, 0.0],
                        hc,
                        threads: norm_threads(n),
                        ts: if mt {
                            [ts(x) as u32, ts(y) as u32, ts(inj) as u32, ts(out) as u32]
                        } else {
                            [0; 4]
                        },
                    });
                    (
                        vec![rng(y, n), rng(inj, hc), rng(x, hc * n)],
                        vec![rng(x, hc * n), rng(out, hc * n)],
                    )
                }
                Op::Norm {
                    x,
                    out,
                    ref w,
                    pre,
                    n,
                    rows,
                    x_stride,
                    out_stride,
                    eps,
                    add,
                } => 'norm: {
                    let threads = norm_threads(n);
                    // Each row its own weights (Nemotron-H's grouped norm).
                    let per_row = w.as_deref().is_some_and(|w| rows > 1 && w.len() == rows * n);
                    if w.as_deref().is_some_and(|w| w.len() != n && !per_row) {
                        return None;
                    }
                    // One row per token when the op has one row, else one dispatch per token.
                    let native = mt && rows == 1;
                    // Prefill: a norm feeding the next op's GEMM makes its half rows too.
                    let fuse = pf
                        && native
                        && !add
                        && pf_norm_half()
                        && n.is_multiple_of(4)
                        && n <= PF_NORM_MAX
                        && matches!(g.ops.get(i + 1), Some(Op::Linear { x: lx, n_in, .. }) if *lx == out && *n_in == n);
                    if fuse {
                        emit.push(MOp::NormHalf {
                            pipe: self.named_pipeline("pf_norm_half")?,
                            x: byte(x),
                            out: byte(out),
                            w: w.as_deref().map(&mut cst),
                            p: NormParams {
                                n: n as u32,
                                eps,
                                has_w: w.is_some() as u32,
                                add: 0,
                                x_stride: ts(x) as u32,
                                o_stride: ts(out) as u32,
                                pre,
                                _p: 0,
                            },
                        });
                        xh_next = Some((out.buf, out.off, n));
                        let span = |v: View, s: usize| rng(v, (rows - 1) * s + n);
                        fused_out = Some(span(out, out_stride));
                        break 'norm (vec![span(x, x_stride)], vec![span(out, out_stride), (PF_RES, 0, usize::MAX)]);
                    }
                    emit.push(MOp::Norm {
                        pipe: self.named_pipeline("dec_rms_norm")?,
                        x: byte(x),
                        out: byte(out),
                        w: w.as_deref().map(&mut cst),
                        p: NormParams {
                            n: n as u32,
                            eps,
                            has_w: w.is_some() as u32,
                            add: add as u32,
                            x_stride: if native { ts(x) } else { x_stride } as u32,
                            o_stride: if native { ts(out) } else { out_stride } as u32,
                            pre,
                            _p: if per_row { n as u32 } else { 0 },
                        },
                        rows,
                        threads,
                        t: mt.then(|| (ts(x), ts(out), native)),
                        rt: if per_row && mt {
                            Some(self.named_pipeline("dec_rms_norm_rt")?)
                        } else {
                            None
                        },
                    });
                    let span = |v: View, s: usize| rng(v, (rows - 1) * s + n);
                    let mut r = vec![span(x, x_stride)];
                    if add {
                        r.push(span(out, out_stride));
                    }
                    (r, vec![span(out, out_stride)])
                }
                Op::Linear {
                    ref w,
                    dev,
                    ref w2,
                    n_out,
                    n_in,
                    x,
                    y,
                    mode,
                } => 'lin: {
                    use crate::gpu::decode::is_streamed;
                    if mode == LinMode::Relu2 && w2.is_some() {
                        return None;
                    }
                    // Prefill: matrix-unit GEMMs where the weights have them.
                    let gemm = |w: &WeightRef, dev: &crate::gpu::DeviceWeight| -> Option<MOp> {
                        let mw = dev.downcast_ref::<super::MetalWeight>()?;
                        let affine = mw.offsets.is_some();
                        let pd = self.mma_pipe(w, affine, n_out, n_in, super::Tile::Dense)?;
                        let ps = self.mma_pipe(w, affine, n_out, n_in, super::Tile::Small)?;
                        let pm = self.mma_pipe(w, affine, n_out, n_in, super::Tile::Mid)?;
                        let (_, elem_bytes, scale_bytes) = super::format_index(w);
                        let s_off = match w {
                            WeightRef::Gguf(m) => super::gguf_s_off(m, mw),
                            _ => mw.scales.as_ref().map(|s| s.offset_bytes / scale_bytes).unwrap_or(0),
                        };
                        Some(MOp::Gemm {
                            pipes: [pd, ps, pm],
                            narrow: self.narrow_tiles(w, n_out, n_in),
                            data: mw.data.id,
                            scales: mw.scales.as_ref().map(|s| s.id).unwrap_or(mw.data.id),
                            w_off: (mw.data.offset_bytes / elem_bytes) as u32,
                            s_off: s_off as u32,
                            offs: mw
                                .offsets
                                .as_ref()
                                .map(|(ob, gpr, gk)| (ob.id, [(ob.offset_bytes / 2) as u32, *gpr, *gk, 0])),
                            n_out,
                            n_in,
                            y: 0,
                            ldy: 0,
                            add: false,
                            pair: None,
                            split: (pf_split > 0 && n_out <= PF_SPLIT_MAX_OUT)
                                .then(|| Some((self.mma_split_pipe(w, affine, n_out, n_in)?, self.named_pipeline("mma_splitk_sum")?)))
                                .flatten()
                                .map(|(p, sum)| (p, sum, pf_split)),
                        })
                    };
                    let mmas = if !pf || is_streamed(dev) || w2.as_ref().is_some_and(|(_, d)| is_streamed(d)) {
                        None
                    } else {
                        match (gemm(w, dev), w2.as_ref().map(|(w2, d2)| gemm(w2, d2))) {
                            (Some(a), None) => Some((a, None)),
                            (Some(a), Some(Some(b))) => Some((a, Some(b))),
                            _ => None,
                        }
                    };
                    if let Some((mut g1, mut g2)) = mmas {
                        // (x itself only when converted here: the GEMMs read the half rows.)
                        let mut r = vec![(PF_RES, 0, usize::MAX)];
                        let mut wv = vec![];
                        // Split-K parts: one region for all such GEMMs (a pair's second its
                        // second half).
                        if let Some(MOp::Gemm {
                            split: Some((_, _, at)), ..
                        }) = g2.as_mut()
                        {
                            *at += PF_SPLIT_FLOATS * 4;
                        }
                        if [Some(&g1), g2.as_ref()]
                            .iter()
                            .any(|g| matches!(g, Some(MOp::Gemm { split: Some(_), .. })))
                        {
                            r.push((PF_RES + 4, 0, usize::MAX));
                            wv.push((PF_RES + 4, 0, usize::MAX));
                        }
                        if xh_of != Some((x.buf, x.off, n_in)) {
                            r.push(rng(x, n_in));
                            emit.push(MOp::XHalf {
                                pipe: self.named_pipeline("x_half")?,
                                x: byte(x),
                                stride: ts(x) as u32,
                                n: n_in as u32,
                            });
                            emit.push(MOp::Barrier);
                            wv.push((PF_RES, 0, usize::MAX));
                            xh_of = Some((x.buf, x.off, n_in));
                        }
                        let set_y = |op: &mut MOp, at: usize, ld: u32| {
                            if let MOp::Gemm { y, ldy, .. } = op {
                                (*y, *ldy) = (at, ld);
                            }
                        };
                        match (mode, g2) {
                            (LinMode::Store, None) => {
                                set_y(&mut g1, byte(y), if ts(y) == n_out { 0 } else { ts(y) as u32 });
                                emit.push(g1);
                            }
                            // Squared ReLU in place after the GEMM.
                            (LinMode::Relu2, None) => {
                                set_y(&mut g1, byte(y), if ts(y) == n_out { 0 } else { ts(y) as u32 });
                                emit.push(g1);
                                emit.push(MOp::Barrier);
                                emit.push(MOp::Ew {
                                    pipe: self.named_pipeline("dec_ew")?,
                                    a: byte(y),
                                    b: byte(y),
                                    out: byte(y),
                                    n: n_out as u32,
                                    p: [6.0, 0.0, 0.0, 0.0],
                                    t: Some((self.named_pipeline("dec_ew_t")?, [ts(y) as u32, ts(y) as u32, ts(y) as u32, 0])),
                                });
                            }
                            // The residual add in the GEMM's stores (same sums as `pf_add_rows`).
                            (LinMode::Add, None) => {
                                set_y(&mut g1, byte(y), ts(y) as u32);
                                if let MOp::Gemm { add, .. } = &mut g1 {
                                    *add = true;
                                }
                                emit.push(g1);
                                r.push(rng(y, n_out));
                            }
                            (LinMode::AddGated(_), None) => {
                                set_y(&mut g1, pf_tmp, 0);
                                emit.push(g1);
                                emit.push(MOp::Barrier);
                                let gv = match mode {
                                    LinMode::AddGated(v) => Some(v),
                                    _ => None,
                                };
                                emit.push(MOp::AddRows {
                                    pipe: self.named_pipeline("pf_add_rows")?,
                                    y: byte(y),
                                    x: pf_tmp,
                                    gate: gv.map_or(0, byte),
                                    n: n_out as u32,
                                    ts: [n_out as u32, ts(y) as u32, gv.map_or(0, ts) as u32, gv.is_some() as u32],
                                });
                                if let Some(v) = gv {
                                    r.push(rng(v, 1));
                                }
                                r.push(rng(y, n_out));
                                r.push((PF_RES + 1, 0, usize::MAX));
                                wv.push((PF_RES + 1, 0, usize::MAX));
                            }
                            // (SwiGLU only: GeGLU's tanh in the stores gave other roundings of
                            // the same values, and no gain on Gemma 4 12B.)
                            (LinMode::SiluPair, Some(g2))
                                if let Some(pp) = pf_pair().then(|| self.pair_gemm(w, dev, w2.as_ref()?, n_out, n_in)).flatten() =>
                            {
                                // Gate, up and their GLU in one GEMM: the f32 rows, whose half
                                // rows the down projection's `XHalf` makes.
                                if let (
                                    MOp::Gemm {
                                        pipes, y: gy, ldy, pair, ..
                                    },
                                    MOp::Gemm {
                                        data,
                                        scales,
                                        w_off,
                                        s_off,
                                        ..
                                    },
                                ) = (&mut g1, &g2)
                                {
                                    *pipes = pp;
                                    (*gy, *ldy) = (byte(y), ts(y) as u32);
                                    *pair = Some((*data, *scales, [*w_off, *s_off, 0, 0]));
                                }
                                emit.push(g1);
                            }
                            (LinMode::SiluPair | LinMode::GeluPair, Some(mut g2)) => {
                                set_y(&mut g1, pf_tmp, 0);
                                set_y(&mut g2, pf_tmp + tokens * n_out * 4, 0);
                                emit.push(g1);
                                emit.push(g2);
                                emit.push(MOp::Barrier);
                                let ts_glu = [n_out as u32, n_out as u32, ts(y) as u32, 0];
                                if pf_glu_half() && n_out <= PF_GLU_MAX {
                                    // With the half rows of the down projection's input.
                                    emit.push(MOp::GluHalf {
                                        pipe: self.named_pipeline("pf_glu_half")?,
                                        g: pf_tmp,
                                        u: pf_tmp + tokens * n_out * 4,
                                        out: byte(y),
                                        n: n_out as u32,
                                        gelu: matches!(mode, LinMode::GeluPair) as u32,
                                        ts: ts_glu,
                                    });
                                    xh_next = Some((y.buf, y.off, n_out));
                                    fused_out = Some(rng(y, n_out));
                                    wv.push((PF_RES, 0, usize::MAX));
                                } else {
                                    emit.push(MOp::Glu {
                                        pipe: self.named_pipeline("dec_glu")?,
                                        g: pf_tmp,
                                        u: pf_tmp + tokens * n_out * 4,
                                        out: byte(y),
                                        n: n_out as u32,
                                        gelu: matches!(mode, LinMode::GeluPair) as u32,
                                        t: Some((self.named_pipeline("dec_glu_t")?, ts_glu)),
                                    });
                                }
                                r.push((PF_RES + 1, 0, usize::MAX));
                                wv.push((PF_RES + 1, 0, usize::MAX));
                            }
                            _ => return None,
                        }
                        wv.push(rng(y, n_out));
                        break 'lin (r, wv);
                    }
                    let (mw, sa) = if is_streamed(dev) {
                        let (m, a) = MvWeight::streamed(w, n_out, n_in)?;
                        (m, Some(a))
                    } else {
                        (MvWeight::dense(w, dev, n_out, n_in)?, None)
                    };
                    let (mw2, sa2) = match w2 {
                        Some((w2, d2)) => {
                            let (m, a) = if is_streamed(d2) {
                                let (m, a) = MvWeight::streamed(w2, n_out, n_in)?;
                                (m, Some(a))
                            } else {
                                (MvWeight::dense(w2, d2, n_out, n_in)?, None)
                            };
                            if m.fmt != mw.fmt || m.gk != mw.gk || m.gpr != mw.gpr {
                                return None; // a pair shares one kernel
                            }
                            (Some(m), a)
                        }
                        None => (None, None),
                    };
                    match (sa, sa2, mw2.is_some()) {
                        (None, None, _) => {}
                        (Some(a), a2, pair) if a2.is_some() == pair => smv = Some((a, a2)),
                        _ => return None, // a pair streams whole or not at all
                    }
                    let (mode, gate) = match mode {
                        LinMode::Store => (MvMode::Store, None),
                        LinMode::Add => (MvMode::Add, None),
                        LinMode::SiluPair => (MvMode::SiluPair, None),
                        LinMode::GeluPair => (MvMode::GeluPair, None),
                        LinMode::AddGated(v) => (MvMode::AddGated, Some(v)),
                        LinMode::Relu2 => (MvMode::Relu2, None),
                    };
                    // The GLU after it (see `dec_glu_after`).
                    let glu = match g.ops.get(i + 1) {
                        Some(&Op::Glu { u, gelu, .. }) if glu_mv.get(i + 1) == Some(&true) => Some((u, gelu)),
                        _ => None,
                    };
                    let (mode, gate) = match glu {
                        Some((u, gelu)) => (if gelu { MvMode::GeluMul } else { MvMode::SiluMul }, Some(u)),
                        None => (mode, gate),
                    };
                    if (mw2.is_some()) != matches!(mode, MvMode::SiluPair | MvMode::GeluPair) {
                        return None;
                    }
                    let (nr, ks) = mv_variant(mw.fmt, n_in);
                    let nr = mv_rows(mw.fmt, n_out, n_in, ks, mw2.is_some(), self.simd_ultra).unwrap_or(nr);
                    let fv = if fast && n_in.is_multiple_of(32) && mode != MvMode::Relu2 {
                        self.fv_pipe(&mw, tt)
                    } else {
                        None
                    };
                    // M3-class GPUs: the exact kernels where the fast one's 32-row threadgroups
                    // are too few to fill the GPU, or the step too short (see `fv_m3_from`).
                    // (Q4_K rows verified up to 8 at once on the exact matrix kernels where they
                    // are faster: see `fv_mma`.)
                    let from = match fv_m3_from(n_out) {
                        Some(f) if fv_mma(mw.fmt, n_out, n_in, ks, mw2.is_some()) => Some(f.max(MVK_MIXED + 1)),
                        f => f,
                    };
                    let fv = match (fv, from) {
                        (Some((p, rows, th)), Some(from)) if from > 1 => {
                            match self.mvk_pipes(mw.fmt, n_out, n_in, ks, tokens.min(tt), mw2.is_some()) {
                                Some(MvkPipe::Exact(e)) if from > MVK_MIXED + 1 => Some(MvkPipe::Exact(e)),
                                Some(MvkPipe::Exact(e)) => Some(MvkPipe::Mixed(std::array::from_fn(|c| e[c]), (p, rows, th), from)),
                                _ => Some(MvkPipe::Fast(p, rows, th)),
                            }
                        }
                        (fv, _) => fv.map(|(p, rows, th)| MvkPipe::Fast(p, rows, th)),
                    };
                    let t = match fv {
                        Some(p) => Some((p, ts(x) as u32, ts(y) as u32, gate.map_or(0, ts) as u32)),
                        None if mt => Some((
                            self.mvk_pipes(mw.fmt, n_out, n_in, ks, tokens.min(tt), mw2.is_some())?,
                            ts(x) as u32,
                            ts(y) as u32,
                            gate.map_or(0, ts) as u32,
                        )),
                        None => None,
                    };
                    // Multi-token kernels keep the one-row variant's reduction order.
                    let (nr, ks) = mv_short(mw.fmt, n_in).unwrap_or((nr, ks));
                    emit.push(MOp::Mv {
                        pipe: self.mv_pipe(mw.fmt, nr, ks)?,
                        nr,
                        ks,
                        w: mw,
                        w2: mw2,
                        x: byte(x),
                        y: byte(y),
                        mode,
                        gate: gate.map_or(0, byte),
                        t,
                        each: (0, 0, 0),
                    });
                    let mut r = vec![rng(x, n_in)];
                    if matches!(mode, MvMode::Add | MvMode::AddGated) {
                        r.push(rng(y, n_out));
                    }
                    if let Some(v) = gate {
                        r.push(rng(v, if glu.is_some() { n_out } else { 1 }));
                    }
                    (r, vec![rng(y, n_out)])
                }
                Op::QkRope {
                    qkv,
                    q_out,
                    kv,
                    nh,
                    nkv,
                    hd,
                    half_rot,
                    q_stride,
                    k_off,
                    v_off,
                    interleaved,
                    q_norm,
                    k_norm,
                    eps,
                    rope,
                    v_norm,
                    v_from_k,
                } => {
                    if hd > 512 || !hd.is_multiple_of(32) || 2 * half_rot > hd || g.rope_halves.get(rope) != Some(&half_rot) {
                        return None;
                    }
                    if nkv > 0
                        && let Some((kh, vh, cap)) = kvh[kv]
                    {
                        emit.push(MOp::PfKvHalf {
                            pipe: self.named_pipeline("pf_kv_half")?,
                            kv,
                            kh,
                            vh,
                            n4: (nkv * hd / 4) as u32,
                            window: kvh_window[kv],
                            cap,
                        });
                    }
                    let kh = nkv > 0 && kv_half[kv];
                    // (`_q`: into q8 caches.)
                    let kq = nkv > 0 && kv_q8[kv];
                    emit.push(MOp::QkRope {
                        pipe: self.named_pipeline(match (kh, kq) {
                            (_, true) => "dec_qk_rope_q",
                            (true, _) => "dec_qk_rope_h",
                            _ => "dec_qk_rope",
                        })?,
                        qkv: byte(qkv),
                        qo: byte(q_out),
                        kv,
                        qn: q_norm.map(&mut cst),
                        kn: k_norm.map(&mut cst),
                        p: QkParams {
                            nh: nh as u32,
                            nkv: nkv as u32,
                            hd: hd as u32,
                            half_rot: half_rot as u32,
                            q_stride: q_stride as u32,
                            k_off: k_off as u32,
                            v_off: v_off as u32,
                            pos: 0,
                            interleaved: interleaved as u32,
                            has_qn: q_norm.is_some() as u32,
                            has_kn: k_norm.is_some() as u32,
                            eps,
                            v_norm: v_norm as u32,
                            v_from_k: v_from_k as u32,
                            _p: [0; 2],
                        },
                        half: if nkv > 0 { kvh[kv] } else { None },
                        cs: g.rope_halves[..rope].iter().map(|h| 2 * h).sum(),
                        t: if mt {
                            Some((
                                self.named_pipeline(match (kh, kq) {
                                    (_, true) => "dec_qk_rope_t_q",
                                    (true, _) => "dec_qk_rope_t_h",
                                    _ => "dec_qk_rope_t",
                                })?,
                                ts(qkv) as u32,
                                ts(q_out) as u32,
                                rope_table(rope),
                            ))
                        } else {
                            None
                        },
                    });
                    let end = (nh * q_stride)
                        .max(k_off + nkv * hd)
                        .max(if v_from_k { 0 } else { v_off + nkv * hd });
                    let mut w = vec![rng(q_out, nh * hd)];
                    if nkv > 0 {
                        w.push((KV_RES + kv, 0, usize::MAX));
                        if kvh[kv].is_some() {
                            w.push((PF_KVH_RES + kvh_slot[kv], 0, usize::MAX));
                        }
                    }
                    (vec![rng(qkv, end)], w)
                }
                Op::Route {
                    x,
                    router,
                    gate,
                    n_exp,
                    h,
                    k,
                    logits,
                    sel,
                    expert_scale,
                    sigmoid,
                    renorm,
                } => 'route: {
                    // Multi-token plans route each token with the single-token kernels.
                    if expert_scale.is_some_and(|s| s.len() != n_exp) {
                        return None;
                    }
                    // (The softmax over all the logits: plain softmax routing only.)
                    if !renorm && (sigmoid.is_some() || expert_scale.is_some()) {
                        return None;
                    }
                    // Sigmoid routing: the selection bias then the scale where `dec_topk` /
                    // `pf_topk` read their per-expert scales.
                    if sigmoid.is_some_and(|(b, _)| b.len() != n_exp || expert_scale.is_some()) {
                        return None;
                    }
                    let sig_cst = sigmoid.map(|(b, sc)| {
                        let mut v = b.to_vec();
                        v.push(sc);
                        v
                    });
                    if router.len() != n_exp * h || gate.is_some_and(|g| g.len() != h) || n_exp > 1024 || k == 0 || k > 64 || k > n_exp {
                        return None;
                    }
                    let mut w = router.to_vec();
                    w.extend_from_slice(gate.unwrap_or(&[]));
                    let rows = n_exp + gate.is_some() as usize;
                    let fmt = MvFmt::Gguf(GgmlType::F32);
                    // The router rows live in the constants buffer (patched in below).
                    let mw = MvWeight {
                        fmt,
                        n_out: rows,
                        n_in: h,
                        data: std::ptr::null_mut(),
                        data_off: cst(&w) as u64,
                        scales: std::ptr::null_mut(),
                        scales_off: 0,
                        offs: std::ptr::null_mut(),
                        offs_off: 0,
                        gpr: (h * 4) as u32,
                        gk: 0,
                    };
                    let (nr, ks) = mv_variant(fmt, h);
                    // Prefill: the experts' logits as an f32 GEMM into the scratch, the shared
                    // expert's gate row as multi-token matvecs.
                    if pf && n_exp.is_multiple_of(64) && h.is_multiple_of(32) && ts(x) == h {
                        let woff = mw.data_off as usize;
                        emit.push(MOp::GemmF32 {
                            pipe: self.named_pipeline(if pf_router_r() { "gemm_f32_r" } else { "gemm_f32_s" })?,
                            w: woff,
                            x: byte(x),
                            y: pf_rt,
                            n_out: n_exp,
                            n_in: h,
                        });
                        if gate.is_some() {
                            let mut gw = mw;
                            gw.n_out = 1;
                            gw.data_off += (n_exp * h * 4) as u64;
                            emit.push(MOp::Mv {
                                pipe: self.mv_pipe(fmt, nr, ks)?,
                                nr,
                                ks,
                                w: gw,
                                w2: None,
                                x: byte(x),
                                y: byte(logits) + n_exp * 4,
                                mode: MvMode::Store,
                                gate: 0,
                                t: Some((
                                    self.mvk_pipes(fmt, 1, h, ks, tokens.min(tt), false)?,
                                    ts(x) as u32,
                                    ts(logits) as u32,
                                    0,
                                )),
                                each: (0, 0, 0),
                            });
                        }
                        emit.push(MOp::Barrier);
                        emit.push(MOp::PfTopk {
                            pipe: self.topk_kernel("pf_topk", n_exp)?.0,
                            logits: pf_rt,
                            sel: byte(sel),
                            n: n_exp as u32,
                            k: k as u32,
                            scale: match &sig_cst {
                                Some(v) => Some(cst(v)),
                                None => expert_scale.map(&mut cst),
                            },
                            ts: [n_exp as u32, ts(sel) as u32, 0, 0],
                            sigmoid: sig_cst.is_some(),
                            all: !renorm,
                        });
                        break 'route (
                            vec![rng(x, h), rng(logits, rows), (PF_RES + 3, 0, usize::MAX)],
                            vec![rng(logits, rows), rng(sel, 2 * k), (PF_RES + 3, 0, usize::MAX)],
                        );
                    }
                    let mvk = if pf {
                        self.mvk_pipes(fmt, n_exp, h, ks, tokens.min(tt), false)
                            .map(|p| (p, ts(x) as u32, ts(logits) as u32, 0))
                    } else {
                        None
                    };
                    emit.push(MOp::Mv {
                        pipe: self.mv_pipe(fmt, nr, ks)?,
                        nr,
                        ks,
                        w: mw,
                        w2: None,
                        x: byte(x),
                        y: byte(logits),
                        mode: MvMode::Store,
                        gate: 0,
                        t: mvk,
                        each: (ts(x) * 4, ts(logits) * 4, 0),
                    });
                    if moe[i] & MOE_ROUTE != 0 {
                        // (The experts' pair kernel picks the top k: `dec_moe_fuse`.)
                        moe_route = Some((logits, n_exp, k));
                        break 'route (vec![rng(x, h)], vec![rng(logits, rows)]);
                    }
                    emit.push(MOp::Barrier);
                    if pf {
                        emit.push(MOp::PfTopk {
                            pipe: self.topk_kernel("pf_topk", n_exp)?.0,
                            logits: byte(logits),
                            sel: byte(sel),
                            n: n_exp as u32,
                            k: k as u32,
                            scale: match &sig_cst {
                                Some(v) => Some(cst(v)),
                                None => expert_scale.map(&mut cst),
                            },
                            ts: [ts(logits) as u32, ts(sel) as u32, 0, 0],
                            sigmoid: sig_cst.is_some(),
                            all: !renorm,
                        });
                    } else {
                        emit.push(MOp::Topk {
                            pipe: self.topk_kernel("dec_topk", n_exp)?.0,
                            logits: byte(logits),
                            sel: byte(sel),
                            n: n_exp as u32,
                            k: k as u32,
                            sigmoid: sig_cst.is_some(),
                            all: !renorm,
                            scale: match &sig_cst {
                                Some(v) => Some(cst(v)),
                                None => expert_scale.map(&mut cst),
                            },
                            t: mt.then(|| (ts(logits) * 4, ts(sel) * 4)),
                            slow: std::env::var("OXINFER_DEC_TOPK").is_ok_and(|v| v == "0") as u32,
                        });
                    }
                    (vec![rng(x, h), rng(logits, rows)], vec![rng(logits, rows), rng(sel, 2 * k)])
                }
                Op::Experts(ref ex) if pf => {
                    // (Experts that add to their output, after a shared expert: the combine
                    // adds; the fused tails of Gemma 4 write.)
                    if ex.edits.is_some() || (ex.add && tails.iter().any(|t| t.experts == i)) {
                        return None;
                    }
                    // Squared-ReLU experts: the up matrices alone (in `gate`), no LoRA updates.
                    if ex.relu2 && (ex.up.is_some() || ex.lora.is_some()) {
                        return None;
                    }
                    let lora = match &ex.lora {
                        Some(l) => {
                            let mut stack = |st: &Option<crate::gpu::decode::LoraStack>| {
                                st.as_ref().map(|st| {
                                    let sc: Vec<f32> = st.scale.iter().map(|&i| f32::from_bits(i)).collect();
                                    XStack {
                                        a: cst(&st.a),
                                        bt: cst(&st.bt),
                                        sc: cst(&sc),
                                        r: st.r as u32,
                                    }
                                })
                            };
                            let (gate_up, dn) = (stack(&l.gate_up), stack(&l.down));
                            let r = gate_up.as_ref().map_or(0, |s| s.r).max(dn.as_ref().map_or(0, |s| s.r)) as usize;
                            Some(PfXLora {
                                down: self.named_pipeline("pfx_lora_down")?,
                                add: self.named_pipeline("pfx_lora_add")?,
                                gate_up,
                                dn,
                                r,
                            })
                        }
                        None => None,
                    };
                    let fused = ex.up.is_none() && !ex.relu2;
                    let n = ex.gate.len();
                    let g_rows = if fused { 2 * ex.inter } else { ex.inter };
                    let affine = |w: &WeightRef| matches!(w, WeightRef::Q4(m) if m.offsets.is_some());
                    let plain_rb = |w: &WeightRef| match w {
                        WeightRef::Gguf(g) if g.block_scales.is_none() => g.row_bytes() as u32,
                        _ => 0,
                    };
                    let pg3 = self.grouped_pipes(&ex.gate[0], affine(&ex.gate[0]), g_rows, ex.h)?;
                    let pd3 = self.grouped_pipes(&ex.down[0], affine(&ex.down[0]), ex.h, ex.inter)?;
                    let (pg, pd) = (pg3[0], pd3[0]);
                    let up = match &ex.up {
                        Some(u) => Some((self.grouped_pipes(&u[0], affine(&u[0]), ex.inter, ex.h)?, plain_rb(&u[0]))),
                        None => None,
                    };
                    // One pipeline per projection: every expert's format must match the first's.
                    let lists = [(&ex.gate[..], g_rows, ex.h, pg), (&ex.down[..], ex.h, ex.inter, pd)];
                    for (ws, n_out, n_in, p) in lists {
                        if ws
                            .iter()
                            .any(|w| self.mma_pipe(w, affine(w), n_out, n_in, super::Tile::Grouped).map(|x| x.0) != Some(p))
                        {
                            return None;
                        }
                    }
                    if let (Some(u), Some((pu, _))) = (&ex.up, up)
                        && u.iter()
                            .any(|w| self.mma_pipe(w, affine(w), ex.inter, ex.h, super::Tile::Grouped).map(|x| x.0) != Some(pu[0]))
                    {
                        return None;
                    }
                    if !ex.h.is_multiple_of(64) || !ex.inter.is_multiple_of(64) {
                        return None;
                    }
                    // Grouped GEMM tables: (data, scales) per expert, from the decode tables (the
                    // experts' tiled copies where they have them: `expert_tables`; their row
                    // lengths flagged for the kernels).
                    let (tabs, _, gq, dq, _) = self.expert_tables(ex, &mut owned, &mut shared, &mut indirect, None, true)?;
                    let flag = |q: (u32, u32)| q.0 & super::GG_TILED;
                    let tiled = [flag(gq), flag(gq), flag(dq)];
                    let copy: MsgNewBufBytes = self.o.msg_send();
                    let mut t16 = [std::ptr::null_mut(); 3];
                    for (j, (&src, dst)) in tabs.iter().zip(t16.iter_mut()).enumerate() {
                        if j == 1 && fused {
                            continue;
                        }
                        let rows = unsafe { std::slice::from_raw_parts(f.contents(src) as *const [u64; 4], n) };
                        let tab: Vec<[u64; 2]> = rows.iter().map(|r| [r[0], r[1]]).collect();
                        *dst = unsafe { copy(self.device, self.sels.new_buffer_bytes, tab.as_ptr() as *const c_void, n * 16, 0) };
                        if dst.is_null() {
                            return None;
                        }
                    }
                    if fused {
                        t16[1] = t16[0];
                    }
                    // `P::s_off` of projection j's GGUF kernels.
                    let rb_of = |w: &WeightRef, j: usize| plain_rb(w) | tiled[j];
                    let up = up.map(|(p, rb)| (p, rb | tiled[1]));
                    // The pair GEMMs (gate and up of one format, quantized, no LoRA updates): the
                    // pipelines, then the up rows' byte offset in an expert's fused tensor and in
                    // its scales; with gate and up apart (`mmagq_*`), the up tensors' row bytes.
                    let (mi, h) = (ex.inter as u32, ex.h as u32);
                    let up_rb = ex.up.as_ref().map(|u| rb_of(&u[0], 1));
                    let (pre, w_rows) = if fused { ("mmagp", mi) } else { ("mmagq", 0) };
                    let same = ex
                        .up
                        .as_ref()
                        .is_none_or(|u| std::mem::discriminant(&u[0]) == std::mem::discriminant(&ex.gate[0]));
                    let pair = match &ex.gate[0] {
                        _ if lora.is_some() || !pf_xpair() || !same || ex.relu2 => None,
                        WeightRef::Gguf(gw)
                            if gw.block_scales.is_none()
                                && ex
                                    .up
                                    .as_ref()
                                    .is_none_or(|u| matches!(&u[0], WeightRef::Gguf(ug) if ug.kind == gw.kind)) =>
                        {
                            Some((
                                format!("{pre}_{}", gw.kind.name()),
                                up_rb.unwrap_or(w_rows * plain_rb(&ex.gate[0])),
                                0,
                            ))
                        }
                        WeightRef::Q8(_) => Some((format!("{pre}_q8"), w_rows * h, w_rows * h / 32)),
                        WeightRef::Q4(m)
                            if m.offsets.is_none()
                                && ex
                                    .up
                                    .as_ref()
                                    .is_none_or(|u| matches!(&u[0], WeightRef::Q4(um) if um.offsets.is_none())) =>
                        {
                            Some((format!("{pre}_q4"), w_rows * h / 2, w_rows * h / 32))
                        }
                        _ => None,
                    }
                    .and_then(|(b, w_up, s_up)| {
                        let p = |s: &str| self.named_pipeline(&format!("{b}{s}"));
                        Some(([p("")?, p("_l")?, p("_s")?], w_up, s_up))
                    });
                    emit.push(MOp::PfExperts(pf_experts.len(), PF_X_ALL));
                    let combine = !tails.iter().any(|t| t.experts == i);
                    pf_experts.push(PfExperts {
                        combine,
                        pipes: (pg3, pd3),
                        pair,
                        up,
                        tabs: t16,
                        row_bytes: (rb_of(&ex.gate[0], 0), rb_of(&ex.down[0], 2)),
                        x: byte(ex.x),
                        x_stride: ts(ex.x) as u32,
                        sel: byte(ex.sel),
                        sel_stride: ts(ex.sel),
                        y: byte(ex.y),
                        y_stride: ts(ex.y) as u32,
                        h: ex.h,
                        inter: ex.inter,
                        k: ex.k,
                        n_exp: n,
                        gelu: ex.gelu,
                        relu2: ex.relu2,
                        add: ex.add,
                        lora,
                    });
                    let mut reads = vec![rng(ex.x, ex.h), rng(ex.sel, 2 * ex.k)];
                    if ex.add {
                        reads.push(rng(ex.y, ex.h));
                    }
                    (reads, vec![rng(ex.y, ex.h)])
                }
                Op::Experts(ref ex) => {
                    if mt && ex.edits.is_some() {
                        return None;
                    }
                    if ex.relu2 && (ex.lora.is_some() || ex.up.is_some()) {
                        return None;
                    }
                    // Experts that stream: on-demand parts of the op's unit, one per expert.
                    let unit = g.units.iter().take_while(|u| u.0 <= i).last().map(|u| u.1);
                    let streamed_unit = match (&g.gate, unit) {
                        (Some(gt), Some(u)) if gt.part_count(u) > 0 => {
                            if gt.part_count(u) != ex.gate.len() {
                                return None;
                            }
                            Some(u)
                        }
                        _ => None,
                    };
                    let mut addrs = Vec::new();
                    let tiles = g.gate.is_none();
                    let (tabs, fused, g, d, pf) = self.expert_tables(
                        ex,
                        &mut owned,
                        &mut shared,
                        &mut indirect,
                        streamed_unit.is_some().then_some(&mut addrs),
                        tiles,
                    )?;
                    if let Some(u) = streamed_unit {
                        sxp = Some(StreamedExperts {
                            mop: 0,
                            unit: u,
                            tabs,
                            addrs,
                            sel: byte(ex.sel),
                            sel_stride: ts(ex.sel) * 4,
                            k: ex.k,
                        });
                    }
                    let edit = match ex.edits {
                        Some((v, n)) => Some((self.named_pipeline("dec_neuron_edit")?, byte(v), n as u32)),
                        None => None,
                    };
                    let lora = match &ex.lora {
                        Some(l) => {
                            let mut stack = |st: &Option<crate::gpu::decode::LoraStack>| {
                                st.as_ref().map(|st| {
                                    let sc: Vec<f32> = st.scale.iter().map(|&i| f32::from_bits(i)).collect();
                                    XStack {
                                        a: cst(&st.a),
                                        bt: cst(&st.bt),
                                        sc: cst(&sc),
                                        r: st.r as u32,
                                    }
                                })
                            };
                            let (gate_up, dn) = (stack(&l.gate_up), stack(&l.down));
                            Some(Box::new(XLora {
                                down: self.named_pipeline("xlora_down")?,
                                act: self.named_pipeline("xlora_act")?,
                                up: self.named_pipeline("xlora_up")?,
                                gate_up,
                                dn,
                                raw: byte(l.raw),
                                u: byte(l.u),
                                t: [ts(l.raw) * 4, ts(l.u) * 4],
                            }))
                        }
                        None => None,
                    };
                    let (pair, nr_pair) = self.expert_kernel(pf.0, g, "pair", None)?;
                    // (The checkpoint's layout: rows of 2 to 4 rounds of chunks a SIMD-group each.)
                    let split = (g.0 & super::GG_TILED == 0).then(|| self.split_pair_pipe(pf.0, ex.h)).flatten();
                    let (mut pair, nr_pair) = split.map_or((pair, nr_pair), |(p, t)| (p, (1, t)));
                    // The router's top k in the pair kernel (`dec_moe_fuse`), else in a stage of
                    // its own before it.
                    let mut route = None;
                    let mut route_reads = None;
                    if moe[i] & MOE_ROUTE != 0 {
                        let (lv, ne, kk) = moe_route.take()?;
                        let name = if split.is_some() {
                            Some(format!("mvx_{}_pairsr", pf.0.name()))
                        } else {
                            (g.0 & super::GG_TILED == 0).then(|| format!("mvx_{}_pairr", pf.0.name()))
                        };
                        match name
                            .and_then(|n| self.named_pipeline(&n))
                            .filter(|&p| self.max_threads(p) >= nr_pair.1)
                        {
                            Some(p) => {
                                pair = p;
                                route = Some((byte(lv), ne as u32, kk as u32, if mt { ts(lv) * 4 } else { 0 }));
                            }
                            None => {
                                emit.push(MOp::Topk {
                                    pipe: self.topk_kernel("dec_topk", ne)?.0,
                                    logits: byte(lv),
                                    sel: byte(ex.sel),
                                    n: ne as u32,
                                    k: kk as u32,
                                    sigmoid: false,
                                    // (`dec_moe_fuse` takes renormalized routing only.)
                                    all: false,
                                    scale: None,
                                    t: mt.then(|| (ts(lv) * 4, ts(ex.sel) * 4)),
                                    slow: std::env::var("OXINFER_DEC_TOPK").is_ok_and(|v| v == "0") as u32,
                                });
                                emit.push(MOp::Barrier);
                            }
                        }
                        route_reads = Some(rng(lv, ne));
                    }
                    let short = if d.0 & super::GG_TILED == 0
                        && (ex.h, ex.inter) == (2048, 512)
                        && short_sum_format(pf.1)
                        && crate::metal::gpu_class() == crate::metal::GpuClass::M3
                    {
                        self.short_sum_pipe(pf.1, false)
                    } else {
                        None
                    };
                    let (sum, nr_sum) = match short {
                        Some(p) => (p, (8, 128)),
                        None => self.expert_kernel(pf.1, d, "sum", None)?,
                    };
                    // (Every token's sums in one dispatch: of the sums' geometry.)
                    let tb = if mt && lora.is_none() && xb_on() {
                        if short.is_some() {
                            self.short_sum_pipe(pf.1, true)
                        } else {
                            self.expert_kernel(pf.1, d, "bsum", Some((nr_sum.0, nr_sum.1 / 32))).map(|k| k.0)
                        }
                    } else {
                        None
                    };
                    emit.push(MOp::Experts {
                        tb,
                        pair,
                        sum,
                        nr: [nr_pair, nr_sum],
                        tabs,
                        fused,
                        gelu: ex.gelu,
                        relu2: ex.relu2,
                        add: ex.add,
                        g,
                        d,
                        x: byte(ex.x),
                        sel: byte(ex.sel),
                        act: byte(ex.act),
                        y: byte(ex.y),
                        h: ex.h,
                        inter: ex.inter,
                        k: ex.k,
                        edit,
                        t: mt.then(|| [ts(ex.x) * 4, ts(ex.sel) * 4, ts(ex.act) * 4, ts(ex.y) * 4]),
                        lora,
                        route,
                        side: None,
                        sum_gate: None,
                    });
                    let mut r = vec![
                        rng(ex.x, ex.h),
                        rng(ex.sel, 2 * ex.k),
                        rng(ex.act, ex.k * ex.inter),
                        rng(ex.y, ex.h),
                    ];
                    if let Some((v, n)) = ex.edits {
                        r.push(rng(v, n * crate::intervene::GPU_ENTRY));
                    }
                    let mut w = vec![rng(ex.act, ex.k * ex.inter), rng(ex.y, ex.h)];
                    if let Some(lr) = route_reads {
                        r.push(lr);
                        w.push(rng(ex.sel, 2 * ex.k));
                    }
                    if let Some(l) = &ex.lora {
                        w.push(rng(l.raw, 2 * ex.k * ex.inter));
                        w.push(rng(
                            l.u,
                            ex.k * l.gate_up.as_ref().map_or(0, |s| s.r).max(l.down.as_ref().map_or(0, |s| s.r)),
                        ));
                    }
                    (r, w)
                }
                Op::AddNorm {
                    y,
                    x,
                    ref wy,
                    scale,
                    next,
                    n,
                    eps,
                } => 'an: {
                    let threads = norm_threads(n);
                    if n > 8 * threads || wy.len() != n || next.is_some_and(|(_, w)| w.len() != n) {
                        return None;
                    }
                    // Gemma 4's MoE layer tail, with the layer's experts' combine and post norms.
                    if let Some(tl) = tails.iter().find(|tl| tl.add_norm == i)
                        && let Some((o, wn)) = next
                    {
                        // (The layer's experts, the last compiled.)
                        let xi = pf_experts.len().checked_sub(1)?;
                        if pf_experts[xi].y != byte(tl.eo) || pf_experts[xi].combine {
                            return None;
                        }
                        emit.push(MOp::PfMoeTail {
                            pipe: self.named_pipeline("pf_moe_tail")?,
                            ex: xi,
                            wd: cst(&tl.wd),
                            we: cst(&tl.we),
                            y: byte(y),
                            x: byte(x),
                            out: byte(o),
                            wy: cst(wy),
                            wn: cst(wn),
                            p: [n as u32, eps.to_bits(), scale.to_bits(), 0],
                            ts: [ts(y) as u32, ts(x) as u32, ts(o) as u32, 0],
                        });
                        xh_next = Some((o.buf, o.off, n));
                        fused_out = Some(rng(o, n));
                        // (y and the experts' outputs are not stored: nothing reads them, see
                        // `pf_moe_tails`.)
                        break 'an (
                            vec![rng(y, n), rng(x, n), (PF_RES + 2, 0, usize::MAX)],
                            vec![rng(x, n), rng(o, n), rng(y, n), rng(tl.eo, n), (PF_RES, 0, usize::MAX)],
                        );
                    }
                    // Prefill: a norm feeding the next op's GEMM makes its half rows too.
                    if let Some((o, wn)) = next
                        && pf
                        && pf_norm_half()
                        && n.is_multiple_of(4)
                        && n <= PF_NORM_MAX
                        && matches!(g.ops.get(i + 1), Some(Op::Linear { x: lx, n_in, .. }) if *lx == o && *n_in == n)
                    {
                        // The norms of the new x it absorbs.
                        let mut ex = [0u32; 4];
                        let (mut ex_out, mut ex_w) = ([0usize; 2], [0usize; 2]);
                        let mut wr = vec![rng(x, n), rng(o, n), (PF_RES, 0, usize::MAX)];
                        for &j in absorb.iter().find(|a| a.0 == i).map_or(&[][..], |a| &a.1[..]) {
                            let Op::Norm { out: no, ref w, .. } = g.ops[j] else { return None };
                            let k = ex[0] as usize;
                            ex[1 + k] = ts(no) as u32;
                            ex_out[k] = byte(no);
                            if let Some(w) = w {
                                ex_w[k] = cst(w);
                                ex[3] |= 1 << k;
                            }
                            ex[0] += 1;
                            wr.push(rng(no, n));
                        }
                        emit.push(MOp::AddNormHalf {
                            pipe: self.named_pipeline("pf_add_norm_half")?,
                            y: byte(y),
                            x: byte(x),
                            out: byte(o),
                            wy: cst(wy),
                            wn: cst(wn),
                            p: [n as u32, eps.to_bits(), scale.to_bits(), 0],
                            ts: [ts(y) as u32, ts(x) as u32, ts(o) as u32, 0],
                            ex,
                            ex_out,
                            ex_w,
                        });
                        xh_next = Some((o.buf, o.off, n));
                        fused_out = Some(rng(o, n));
                        break 'an (vec![rng(y, n), rng(x, n)], wr);
                    }
                    // The norm after it, taken (`dec_norm_after`): its out, weights and eps.
                    let (next, eps2) = match (next, g.ops.get(i + 1)) {
                        (
                            None,
                            Some(&Op::Norm {
                                out,
                                w: Some(ref w),
                                eps: e2,
                                ..
                            }),
                        ) if norm_after.get(i + 1) == Some(&true) => (Some((out, &w[..])), Some(e2)),
                        _ => (next, None),
                    };
                    // A norm added into y right before (see `dec_norm_pre`).
                    let pre = match pre_norm[i].map(|j| &g.ops[j]) {
                        Some(Op::Norm {
                            x: e,
                            w: Some(w),
                            eps,
                            x_stride,
                            out_stride,
                            ..
                        }) => Some((
                            *e,
                            cst(w),
                            NormParams {
                                n: n as u32,
                                eps: *eps,
                                has_w: 1,
                                add: 1,
                                x_stride: *x_stride as u32,
                                o_stride: *out_stride as u32,
                                pre: 1.0,
                                _p: 0,
                            },
                        )),
                        _ => None,
                    };
                    emit.push(MOp::AddNorm {
                        pipe: self.named_pipeline(if pre.is_some() { "dec_norm_add_norm" } else { "dec_add_norm" })?,
                        y: byte(y),
                        x: byte(x),
                        out: next.map_or(byte(x), |(o, _)| byte(o)),
                        wy: cst(wy),
                        wn: next.map_or(0, |(_, w)| cst(w)),
                        p: [
                            n as u32,
                            eps.to_bits(),
                            scale.to_bits(),
                            eps2.map_or(next.is_some() as u32, f32::to_bits),
                        ],
                        threads,
                        t: if mt {
                            let o = next.map_or(x, |(o, _)| o);
                            Some((
                                self.named_pipeline("dec_add_norm_t")?,
                                [ts(y) as u32, ts(x) as u32, ts(o) as u32, 0],
                            ))
                        } else {
                            None
                        },
                        pre: pre.map(|(e, w, np)| (byte(e), w, np)),
                    });
                    let mut w = vec![rng(x, n)];
                    w.extend(next.map(|(o, _)| rng(o, n)));
                    let mut r = vec![rng(y, n), rng(x, n)];
                    if let Some((e, ..)) = pre {
                        r.push(rng(e, n));
                        w.push(rng(y, n));
                    }
                    (r, w)
                }
                Op::Ew { kind, a, b, out, n } => {
                    use crate::gpu::decode::Ew;
                    let (mut one, mut many) = ("dec_ew", "dec_ew_t");
                    let p = match kind {
                        Ew::Scale(s) => [0.0, s, 0.0, 0.0],
                        Ew::Softcap(c) => [1.0, c, 0.0, 0.0],
                        Ew::Combine { sa, sb, s } => [2.0, sa, sb, s],
                        Ew::SiluScale(s) => [3.0, s, 0.0, 0.0],
                        // Kernels of their own (blocks of 16 read whole: not in place).
                        Ew::Nvfp4Act { gs } => {
                            if !nvfp4_act_on() || !n.is_multiple_of(16) || a.buf == out.buf {
                                return None;
                            }
                            (one, many) = ("dec_nvfp4_act", "dec_nvfp4_act_t");
                            [gs, 0.0, 0.0, 0.0]
                        }
                    };
                    if matches!(kind, Ew::Combine { .. }) && b.is_none() {
                        return None;
                    }
                    emit.push(MOp::Ew {
                        pipe: self.named_pipeline(one)?,
                        a: byte(a),
                        b: byte(b.unwrap_or(a)),
                        out: byte(out),
                        n: n as u32,
                        p,
                        t: if mt {
                            Some((
                                self.named_pipeline(many)?,
                                [ts(a) as u32, ts(b.unwrap_or(a)) as u32, ts(out) as u32, 0],
                            ))
                        } else {
                            None
                        },
                    });
                    let mut r = vec![rng(a, n)];
                    r.extend(b.map(|b| rng(b, n)));
                    (r, vec![rng(out, n)])
                }
                Op::HcPre { gate, xn, out, n, hc } => {
                    emit.push(MOp::Ew {
                        pipe: self.named_pipeline("dec_ew")?,
                        a: byte(gate),
                        b: byte(xn),
                        out: byte(out),
                        n: n as u32,
                        p: [4.0, hc as f32, 0.0, 1.0 / hc as f32],
                        t: if mt {
                            Some((
                                self.named_pipeline("dec_ew_t")?,
                                [ts(gate) as u32, ts(xn) as u32, ts(out) as u32, 0],
                            ))
                        } else {
                            None
                        },
                    });
                    (vec![rng(gate, hc * n), rng(xn, hc * n)], vec![rng(out, n)])
                }
                Op::HcPost { x, y, inj, n, hc } => {
                    emit.push(MOp::Ew {
                        pipe: self.named_pipeline("dec_ew")?,
                        a: byte(y),
                        b: byte(inj),
                        out: byte(x),
                        n: (hc * n) as u32,
                        p: [5.0, n as f32, 1.0 / hc as f32, 0.0],
                        t: if mt {
                            Some((self.named_pipeline("dec_ew_t")?, [ts(y) as u32, ts(inj) as u32, ts(x) as u32, 0]))
                        } else {
                            None
                        },
                    });
                    (vec![rng(y, n), rng(inj, hc), rng(x, hc * n)], vec![rng(x, hc * n)])
                }
                Op::PleGate { k, q, v, out, n, hc } => {
                    emit.push(MOp::PleGate {
                        pipe: self.named_pipeline("dec_ple_gate")?,
                        k: byte(k),
                        q: byte(q),
                        v: byte(v),
                        out: byte(out),
                        n: n as u32,
                        hc: hc as u32,
                        t: if mt {
                            Some((
                                self.named_pipeline("dec_ple_gate_t")?,
                                [ts(k) as u32, ts(q) as u32, ts(v) as u32, ts(out) as u32],
                            ))
                        } else {
                            None
                        },
                    });
                    (vec![rng(k, hc * n), rng(q, hc * n), rng(v, n)], vec![rng(out, hc * n)])
                }
                Op::LoraDown { ref a, x, u, r, n_in } => {
                    let nch = crate::gpu::decode::lora_chunks(n_in);
                    emit.push(MOp::LoraDown {
                        pipe: self.named_pipeline("lora_down")?,
                        a: cst(a),
                        x: byte(x),
                        u: byte(u),
                        p: LoraParams {
                            n_in: n_in as u32,
                            r: r as u32,
                            n_out: nch as u32,
                            xs: ts(x) as u32,
                            us: ts(u) as u32,
                            ys: 0,
                            gs: 0,
                            // (LoraDown: whether x and its rows are 16-byte aligned, for float4 loads.)
                            has_gate: (byte(x) % 16 == 0 && ts(x) % 4 == 0 && n_in % 4 == 0) as u32,
                        },
                    });
                    (vec![rng(x, n_in)], vec![rng(u, r * nch)])
                }
                Op::LoraUp {
                    ref bt,
                    ref scale,
                    u,
                    y,
                    gate,
                    r,
                    n_in,
                    n_out,
                } => {
                    let nch = crate::gpu::decode::lora_chunks(n_in);
                    let sc: Vec<f32> = scale.iter().map(|&i| f32::from_bits(i)).collect();
                    emit.push(MOp::LoraUp {
                        pipe: self.named_pipeline("lora_up")?,
                        bt: cst(bt),
                        sc: cst(&sc),
                        u: byte(u),
                        y: byte(y),
                        gate: gate.map(byte),
                        p: LoraParams {
                            n_in: nch as u32,
                            r: r as u32,
                            n_out: n_out as u32,
                            xs: 0,
                            us: ts(u) as u32,
                            ys: ts(y) as u32,
                            gs: gate.map_or(0, ts) as u32,
                            has_gate: gate.is_some() as u32,
                        },
                    });
                    let mut rd = vec![rng(u, r * nch), rng(y, n_out)];
                    rd.extend(gate.map(|v| rng(v, 1)));
                    (rd, vec![rng(y, n_out)])
                }
                Op::LoopBlend {
                    a,
                    u,
                    v,
                    out,
                    coef,
                    n,
                    hc,
                    eps,
                } => {
                    if coef.len() != if u.is_some() { 3 } else { 2 } * hc * n {
                        return None;
                    }
                    let uv = u.unwrap_or(a);
                    emit.push(MOp::LoopBlend {
                        pipe: self.named_pipeline("dec_loop_blend")?,
                        a: byte(a),
                        u: byte(uv),
                        v: byte(v),
                        out: byte(out),
                        coef: cst(coef),
                        hc: hc as u32,
                        p: [n as u32, hc as u32, u.is_some() as u32, eps.to_bits()],
                        t: if mt {
                            Some((
                                self.named_pipeline("dec_loop_blend_t")?,
                                [ts(a) as u32, ts(uv) as u32, ts(v) as u32, ts(out) as u32],
                            ))
                        } else {
                            None
                        },
                    });
                    (vec![rng(a, hc * n), rng(uv, hc * n), rng(v, hc * n)], vec![rng(out, hc * n)])
                }
                Op::Fold { x, out, n, fold } => {
                    let bl = fold.block;
                    if (fold.regular && !bl.trailing_zeros().is_multiple_of(2))
                        || !(2..=1024).contains(&bl)
                        || !n.is_multiple_of(bl)
                        || !(fold.signs.is_empty() || fold.signs.len() == n)
                    {
                        return None;
                    }
                    let (hd, nk, rp) = fold.perm.unwrap_or((0, 0, 0));
                    if fold.perm.is_some() && hd * nk * rp != n {
                        return None;
                    }
                    emit.push(MOp::Fold {
                        pipe: self.named_pipeline("dec_fold")?,
                        x: byte(x),
                        out: byte(out),
                        signs: if fold.signs.is_empty() { 0 } else { cst(&fold.signs) },
                        p: FoldParams {
                            n: n as u32,
                            block: bl as u32,
                            hd: hd as u32,
                            nk: nk as u32,
                            rep: rp as u32,
                            xs: if mt { ts(x) as u32 } else { 0 },
                            os: if mt { ts(out) as u32 } else { 0 },
                            has_signs: !fold.signs.is_empty() as u32,
                            // (The CPU's `fwht` scale, rounded the same way.)
                            scale: 1.0 / (bl as f32).sqrt(),
                            // ConvRot's regular rotation (radix-4) instead of Sylvester's.
                            _p: [fold.regular as u32, 0, 0],
                        },
                    });
                    (vec![rng(x, n)], vec![rng(out, n)])
                }
                Op::Glu { g: gv, u, out, n, gelu } => {
                    emit.push(MOp::Glu {
                        pipe: self.named_pipeline("dec_glu")?,
                        g: byte(gv),
                        u: byte(u),
                        out: byte(out),
                        n: n as u32,
                        gelu: gelu as u32,
                        t: if mt {
                            Some((self.named_pipeline("dec_glu_t")?, [ts(gv) as u32, ts(u) as u32, ts(out) as u32, 0]))
                        } else {
                            None
                        },
                    });
                    (vec![rng(gv, n), rng(u, n)], vec![rng(out, n)])
                }
                Op::Steer {
                    x,
                    n,
                    hot,
                    cold,
                    n_add,
                    n_items,
                } => {
                    if mt || n_items > crate::intervene::GPU_MAX_ITEMS {
                        return None;
                    }
                    emit.push(MOp::Steer {
                        pipe: self.named_pipeline("dec_steer")?,
                        x: byte(x),
                        hot: byte(hot),
                        cold: byte(cold),
                        p: [n as u32, n_add as u32, n_items as u32, 0],
                    });
                    (
                        vec![
                            rng(x, n),
                            rng(hot, n_add.next_multiple_of(4) + crate::intervene::GPU_ENTRY * n_items),
                            rng(cold, (n_add + 2 * n_items) * n),
                        ],
                        vec![rng(x, n)],
                    )
                }
                Op::NeuronEdit { act, hot, n } => {
                    if mt {
                        return None;
                    }
                    emit.push(MOp::NeuronEdit {
                        pipe: self.named_pipeline("dec_neuron_edit")?,
                        act: byte(act),
                        hot: byte(hot),
                        n: n as u32,
                    });
                    // The edited neurons are anywhere in the activation: the whole buffer.
                    (
                        vec![(act.buf, 0, usize::MAX), rng(hot, n * crate::intervene::GPU_ENTRY)],
                        vec![(act.buf, 0, usize::MAX)],
                    )
                }
                Op::GdnConv {
                    x,
                    out,
                    state,
                    w,
                    dim,
                    kc,
                    bias,
                } => {
                    if kc < 2 || w.len() != dim * kc || g.states.get(state) != Some(&((kc - 1) * dim)) {
                        return None;
                    }
                    if bias.is_some_and(|b| b.len() != dim) {
                        return None;
                    }
                    emit.push(MOp::GdnConv {
                        bias: bias.map(&mut cst),
                        pipe: self.named_pipeline(if bias.is_some() { "dec_mamba_conv" } else { "dec_gdn_conv" })?,
                        x: byte(x),
                        out: byte(out),
                        state,
                        w: cst(w),
                        dim: dim as u32,
                        kc: kc as u32,
                        t: if mt {
                            Some((self.named_pipeline("dec_gdn_conv_t")?, ts(x) as u32, ts(out) as u32))
                        } else {
                            None
                        },
                    });
                    (
                        vec![rng(x, dim), (KV_RES * 2 + state, 0, usize::MAX)],
                        vec![rng(out, dim), (KV_RES * 2 + state, 0, usize::MAX)],
                    )
                }
                Op::Mamba2(ref m) => {
                    let ok = m.ng > 0
                        && (!mt || ts(m.z) == ts(m.dt))
                        && m.nh.is_multiple_of(m.ng)
                        && m.ns.is_multiple_of(32)
                        && m.ns <= 256
                        && m.a.len() == m.nh
                        && m.d.len() == m.nh
                        && m.dt_bias.len() == m.nh
                        && g.states.get(m.state) == Some(&(m.nh * m.hd * m.ns));
                    if !ok {
                        return None;
                    }
                    let mut v = m.a.to_vec();
                    v.extend_from_slice(m.d);
                    v.extend_from_slice(m.dt_bias);
                    emit.push(MOp::Mamba2 {
                        pipe: self.named_pipeline("dec_mamba2")?,
                        xbc: byte(m.xbc),
                        z: byte(m.z),
                        dt: byte(m.dt),
                        out: byte(m.out),
                        state: m.state,
                        cst: cst(&v),
                        p: Mamba2Params {
                            nh: m.nh as u32,
                            hd: m.hd as u32,
                            ng: m.ng as u32,
                            ns: m.ns as u32,
                            dt_min: m.dt_min,
                            dt_max: m.dt_max,
                            _p0: 0,
                            _p1: 0,
                        },
                        t: if mt {
                            Some((
                                self.named_pipeline("dec_mamba2_t")?,
                                [0, ts(m.xbc) as u32, ts(m.z) as u32, ts(m.out) as u32],
                            ))
                        } else {
                            None
                        },
                        ssd: match pf_ssd_off {
                            Some(off) if pf && ssd_shape(m) => {
                                Some((self.named_pipeline("pf_ssd_chunk")?, self.named_pipeline("pf_ssd_state")?, off))
                            }
                            _ => None,
                        },
                    });
                    let inner = m.nh * m.hd;
                    (
                        vec![
                            rng(m.xbc, inner + 2 * m.ng * m.ns),
                            rng(m.z, inner),
                            rng(m.dt, m.nh),
                            (KV_RES * 2 + m.state, 0, usize::MAX),
                        ],
                        vec![rng(m.out, inner), (KV_RES * 2 + m.state, 0, usize::MAX)],
                    )
                }
                Op::GdnRule(ref r) if pf => {
                    if !r.hdk.is_multiple_of(32)
                        || r.hdk > 256
                        || !r.hdv.is_multiple_of(32)
                        || r.hdv > 1024
                        || r.nk == 0
                        || !r.nv.is_multiple_of(r.nk)
                    {
                        return None;
                    }
                    if g.states.get(r.state) != Some(&(r.nv * r.hdk * r.hdv)) || r.norm_w.len() != r.hdv {
                        return None;
                    }
                    // pf_gdn_rule reads b then a from one row.
                    if r.a.buf != r.b.buf || r.a.off != r.b.off + r.nv {
                        return None;
                    }
                    let mut v = r.decay_coef.to_vec();
                    v.extend_from_slice(r.dt_bias);
                    let key_dim = r.nk * r.hdk;
                    emit.push(MOp::PfGdn {
                        rule: self.named_pipeline("pf_gdn_rule")?,
                        norm: self.named_pipeline("pf_gated_norm")?,
                        c: byte(r.c),
                        ba: byte(r.b),
                        z: byte(r.z),
                        out: byte(r.out),
                        state: r.state,
                        cst: cst(&v),
                        norm_w: cst(r.norm_w),
                        p: GdnRuleParams {
                            nk: r.nk as u32,
                            nv: r.nv as u32,
                            key_dim: key_dim as u32,
                            tiled: r.tiled as u32,
                            eps: r.eps,
                            qscale: (r.hdk as f32).powf(-0.5),
                            hdk: r.hdk as u32,
                            hdv: r.hdv as u32,
                        },
                        ts: [ts(r.c) as u32, ts(r.b) as u32, ts(r.out) as u32],
                        zs: ts(r.z) as u32,
                        eps: r.eps,
                        sigmoid: r.sigmoid_gate,
                    });
                    let vd = r.nv * r.hdv;
                    (
                        vec![
                            rng(r.c, 2 * key_dim + vd),
                            rng(r.z, vd),
                            rng(r.b, 2 * r.nv),
                            (KV_RES * 2 + r.state, 0, usize::MAX),
                            (PF_RES + 1, 0, usize::MAX),
                        ],
                        vec![rng(r.out, vd), (KV_RES * 2 + r.state, 0, usize::MAX), (PF_RES + 1, 0, usize::MAX)],
                    )
                }
                Op::GdnRule(ref r) => {
                    let ok_dims = r.hdk.is_multiple_of(32)
                        && r.hdk <= 256
                        && r.hdv.is_multiple_of(32)
                        && r.hdk / 32 * r.hdv <= 1024
                        && r.hdv >= r.hdk.min(32);
                    if !ok_dims || r.nk == 0 || !r.nv.is_multiple_of(r.nk) {
                        return None;
                    }
                    if g.states.get(r.state) != Some(&(r.nv * r.hdk * r.hdv)) || r.norm_w.len() != r.hdv {
                        return None;
                    }
                    if mt && (r.z.buf != r.b.buf || r.a.buf != r.b.buf) {
                        return None; // one stride for z, b and a
                    }
                    let mut v = r.decay_coef.to_vec();
                    v.extend_from_slice(r.dt_bias);
                    v.extend_from_slice(r.norm_w);
                    let key_dim = r.nk * r.hdk;
                    let (pipe, pipe_t, threads) = self.gdn_rule_kernels(r.hdk, r.hdv, mt)?;
                    emit.push(MOp::GdnRule {
                        pipe,
                        threads: threads as u32,
                        c: byte(r.c),
                        z: byte(r.z),
                        b: byte(r.b),
                        a: byte(r.a),
                        out: byte(r.out),
                        state: r.state,
                        cst: cst(&v),
                        p: GdnRuleParams {
                            nk: r.nk as u32,
                            nv: r.nv as u32,
                            key_dim: key_dim as u32,
                            tiled: r.tiled as u32 | (r.sigmoid_gate as u32) << 1,
                            eps: r.eps,
                            qscale: (r.hdk as f32).powf(-0.5),
                            hdk: r.hdk as u32,
                            hdv: r.hdv as u32,
                        },
                        t: if mt {
                            Some((pipe_t?, ts(r.c) as u32, ts(r.b) as u32, ts(r.out) as u32))
                        } else {
                            None
                        },
                    });
                    let vd = r.nv * r.hdv;
                    (
                        vec![
                            rng(r.c, 2 * key_dim + vd),
                            rng(r.z, vd),
                            rng(r.b, r.nv),
                            rng(r.a, r.nv),
                            (KV_RES * 2 + r.state, 0, usize::MAX),
                        ],
                        vec![rng(r.out, vd), (KV_RES * 2 + r.state, 0, usize::MAX)],
                    )
                }
                Op::QsaKey {
                    k,
                    kv,
                    d,
                    ratio,
                    norm,
                    eps,
                    half_rot,
                    rope,
                } => {
                    if d > 512
                        || norm.len() != d
                        || ratio == 0
                        || 2 * half_rot > d
                        || g.rope_halves.get(rope) != Some(&half_rot)
                        || g.kv.get(kv) != Some(&(1, d))
                    {
                        return None;
                    }
                    emit.push(MOp::QsaKey {
                        pipe: self.named_pipeline("dec_qsa_key")?,
                        k: byte(k),
                        kv,
                        w: cst(norm),
                        p: QsaKeyParams {
                            d: d as u32,
                            r: ratio as u32,
                            half_rot: half_rot as u32,
                            pos: 0,
                            t: 1,
                            eps,
                            inv_r: 1.0 / ratio as f32,
                            k_stride: ts(k) as u32,
                            cs_stride: 2 * half_rot as u32,
                            _p: [0; 3],
                        },
                        cs: g.rope_halves[..rope].iter().map(|h| 2 * h).sum(),
                        t: mt.then(|| rope_table(rope)),
                    });
                    (vec![rng(k, d), (KV_RES + kv, 0, usize::MAX)], vec![(KV_RES + kv, 0, usize::MAX)])
                }
                Op::QsaSelect {
                    q,
                    kv,
                    nh,
                    d,
                    ratio,
                    top,
                    norm,
                    eps,
                    scale,
                    half_rot,
                    rope,
                    scores,
                    cap,
                    sel,
                } => {
                    if nh > 8 || nh * d > 1024 || norm.len() != d || ratio == 0 || top == 0 || !d.is_multiple_of(8) {
                        return None;
                    }
                    if 2 * half_rot > d || g.rope_halves.get(rope) != Some(&half_rot) || g.kv.get(kv) != Some(&(1, d)) {
                        return None;
                    }
                    max_len = max_len.min(cap * ratio);
                    let (scorer, lanes) = qsa_scorer(nh, d);
                    emit.push(MOp::QsaScore {
                        pipe: self.named_pipeline(scorer)?,
                        lanes,
                        q: byte(q),
                        kv,
                        w: cst(norm),
                        p: QsaScoreParams {
                            nh: nh as u32,
                            d: d as u32,
                            half_rot: half_rot as u32,
                            pos: 0,
                            r: ratio as u32,
                            eps,
                            scale,
                            q_stride: 0,
                        },
                        top,
                        cs: g.rope_halves[..rope].iter().map(|h| 2 * h).sum(),
                        scores: byte(scores),
                        t: mt.then(|| (ts(q) * 4, ts(scores) * 4 * tokens, rope_table(rope))),
                        sel: if mt {
                            Some((self.named_pipeline("dec_qsa_topk")?, byte(sel), ts(sel) * 4))
                        } else {
                            None
                        },
                    });
                    if !mt {
                        emit.push(MOp::Barrier);
                        emit.push(MOp::QsaTopk {
                            pipe: self.named_pipeline("dec_qsa_topk")?,
                            scores: byte(scores),
                            sel: byte(sel),
                            top,
                            r: ratio,
                        });
                    }
                    (
                        vec![rng(q, nh * d), (KV_RES + kv, 0, usize::MAX)],
                        vec![rng(scores, cap), rng(sel, (top + 1) * ratio)],
                    )
                }
                Op::AttendSel {
                    q,
                    out,
                    kv,
                    nh,
                    nkv,
                    hd,
                    scale,
                    gate,
                    sel,
                    ratio,
                    top,
                } if pf => {
                    let d = hd / 32;
                    if !hd.is_multiple_of(32) || !matches!(d, 2 | 4 | 8 | 16) || nkv == 0 || !nh.is_multiple_of(nkv) || ratio == 0 {
                        return None;
                    }
                    if g.kv.get(kv) != Some(&(nkv, hd)) {
                        return None;
                    }
                    let rep = nh / nkv;
                    // Query heads per threadgroup: more than decoding's (each key and value row is
                    // read once for them), G * D <= 32 (measured: 2x faster than 16, more spills).
                    let grp = [8, 4, 2, 1]
                        .into_iter()
                        .find(|&g| rep.is_multiple_of(g) && g * d <= 32)
                        .unwrap_or(1);
                    emit.push(MOp::PfAttn {
                        pipe: self.named_pipeline(&format!("pfa_{d}_{grp}"))?,
                        grp,
                        q: byte(q),
                        out: byte(out),
                        kv,
                        gate: gate.map_or(0, |(v, _)| boff[v.buf]),
                        sel: byte(sel),
                        p: AttnParams {
                            nh: nh as u32,
                            nkv: nkv as u32,
                            len: 0,
                            lo: 0,
                            scale,
                            has_gate: gate.is_some() as u32,
                            g_stride: gate.map_or(0, |(_, s)| s as u32),
                            g_off: gate.map_or(0, |(v, _)| v.off as u32),
                            nsplit: 1,
                            chunk: 0,
                            _p: [0; 2],
                        },
                        a: [
                            0,
                            ratio as u32,
                            top as u32,
                            ts(sel) as u32,
                            ts(q) as u32,
                            ts(out) as u32,
                            gate.map_or(0, |(v, _)| ts(v)) as u32,
                            0,
                        ],
                    });
                    let mut r = vec![rng(q, nh * hd), (KV_RES + kv, 0, usize::MAX), rng(sel, (top + 1) * ratio)];
                    if let Some((v, s)) = gate {
                        r.push(rng(v, nh * s));
                    }
                    (r, vec![rng(out, nh * hd)])
                }
                Op::AttendSel {
                    q,
                    out,
                    kv,
                    nh,
                    nkv,
                    hd,
                    scale,
                    gate,
                    sel,
                    ratio,
                    top,
                } => {
                    let d = hd / 32;
                    if !hd.is_multiple_of(32) || !matches!(d, 2 | 4 | 8 | 16) || nkv == 0 || !nh.is_multiple_of(nkv) || ratio == 0 {
                        return None;
                    }
                    if g.kv.get(kv) != Some(&(nkv, hd)) {
                        return None;
                    }
                    part_floats = part_floats.max(nh * ATTN_MAX_SPLIT * (hd + 2));
                    let rep = nh / nkv;
                    let grp = [8, 4, 2, 1]
                        .into_iter()
                        .find(|&g| rep.is_multiple_of(g) && g * d <= 16)
                        .unwrap_or(1);
                    emit.push(MOp::Attn {
                        grp,
                        pipe: self.named_pipeline(&format!("dec_attn_{d}_{grp}"))?,
                        narrow: [None; 2],
                        combine: self.named_pipeline("dec_attn_combine")?,
                        hd: hd as u32,
                        q: byte(q),
                        out: byte(out),
                        kv,
                        gate: gate.map(|(v, _)| boff[v.buf]),
                        window: None,
                        p: AttnParams {
                            nh: nh as u32,
                            nkv: nkv as u32,
                            len: 0,
                            lo: 0,
                            scale,
                            has_gate: gate.is_some() as u32,
                            g_stride: gate.map_or(0, |(_, s)| s as u32),
                            g_off: gate.map_or(0, |(v, _)| v.off as u32),
                            nsplit: 1,
                            chunk: 0,
                            _p: [0; 2],
                        },
                        threads: 256,
                        t: mt.then(|| (ts(q) * 4, ts(out) * 4, gate.map_or(0, |(v, _)| ts(v) * 4))),
                        block: None,
                        sel: Some((
                            self.named_pipeline(&format!("dec_attn_sel_{d}_{grp}"))?,
                            byte(sel),
                            ratio,
                            top,
                            ts(sel) * 4,
                        )),
                        rope: None,
                        v: None,
                    });
                    let mut r = vec![rng(q, nh * hd), (KV_RES + kv, 0, usize::MAX), rng(sel, (top + 1) * ratio)];
                    if let Some((v, s)) = gate {
                        r.push(rng(v, nh * s));
                    }
                    (r, vec![rng(out, nh * hd)])
                }
                Op::Attend {
                    q,
                    out,
                    kv,
                    nh,
                    nkv,
                    hd,
                    scale,
                    window,
                    gate,
                    block,
                } if pf && block.is_none() && pf_flash() && matches!(hd, 64 | 128 | 256 | 512) => {
                    if nkv == 0 || !nh.is_multiple_of(nkv) || g.kv.get(kv) != Some(&(nkv, hd)) {
                        return None;
                    }
                    // Heads of 256 and 512 split their dimensions over SIMD-groups (`pffs_*`);
                    // on the matrix units (`pfm_*`), queries and threads per threadgroup as the
                    // kernels' instances.
                    // (`pff_q_*`, `pffs_q_*`: over q8 caches, on any GPU.)
                    let kq = if kv_q8[kv] { "q_" } else { "" };
                    let (alt, aqt, athreads) = match hd {
                        256 => (format!("pffs_{kq}256"), 32, 256),
                        512 => (format!("pffs_{kq}512"), 16, 256),
                        _ => (format!("pff_{kq}{hd}"), 32, 128),
                    };
                    let alt = (self.named_pipeline(&alt)?, aqt, athreads);
                    let mut half = kvh[kv];
                    // Half caches are the kernels' half rows themselves. Their keys are rounded
                    // already, and half queries for unscaled scores move the output no more than
                    // f32 ones (Gemma 4 E4B at 7000 tokens, KL of 32 greedy steps against f32
                    // caches 1.0e-6 with half queries, 4.3e-6 with f32 ones times the half keys,
                    // CPU against GPU 1.2e-3) at up to twice the speed (`pf_attn_bench` 8 x 512
                    // heads, 2048 queries after 30000 positions: 93.6 -> 48.0 ms).
                    let cache_half = kv_half[kv];
                    let precise = pf_precise_scores(scale, hd) && !cache_half;
                    let mma = match (hd, precise) {
                        (64, false) => Some(("pfm_64", 32, 128)),
                        (128, false) => Some(("pfm_128", 32, 128)),
                        (256, false) => Some(("pfm_256", 16, 128)),
                        (512, false) => Some(("pfm_512", 16, 256)),
                        (64, true) => Some(("pfmq_64", 32, 128)),
                        (128, true) => Some(("pfmq_128", 16, 128)),
                        (256, true) => Some(("pfmq_256", 16, 128)),
                        _ => None,
                    }
                    .filter(|_| (half.is_some() || cache_half) && !kv_q8[kv])
                    .and_then(|(n, q, th)| Some((self.named_pipeline(n)?, q, th)))
                    // (`pfm_512` on 256 threads: where the device takes them of it.)
                    .filter(|&(p, _, th)| self.max_threads(p) >= th);
                    if mma.is_none() {
                        if cache_half {
                            // (No f32 kernel reads half caches.)
                            return None;
                        }
                        half = None;
                    }
                    let (pipe, qt, threads) = mma.unwrap_or(alt);
                    emit.push(MOp::PfFlash {
                        cache_half,
                        half,
                        alt,
                        pipe,
                        qt,
                        threads,
                        q: byte(q),
                        out: byte(out),
                        kv,
                        gate: gate.map_or(0, |(v, _)| boff[v.buf]),
                        nh,
                        a: [
                            0,
                            0,
                            nh as u32,
                            nkv as u32,
                            scale.to_bits(),
                            window.unwrap_or(0) as u32,
                            ts(q) as u32,
                            ts(out) as u32,
                            gate.map_or(0, |(v, _)| ts(v)) as u32,
                            gate.map_or(0, |(v, _)| v.off) as u32,
                            gate.map_or(0, |(_, s)| s) as u32,
                            gate.is_some() as u32,
                        ],
                    });
                    let mut r = vec![rng(q, nh * hd), (KV_RES + kv, 0, usize::MAX)];
                    if half.is_some() {
                        r.push((PF_KVH_RES + kvh_slot[kv], 0, usize::MAX));
                    }
                    if let Some((v, s)) = gate {
                        r.push(rng(v, nh * s));
                    }
                    (r, vec![rng(out, nh * hd)])
                }
                Op::Attend {
                    q,
                    out,
                    kv,
                    nh,
                    nkv,
                    hd,
                    scale,
                    window,
                    gate,
                    block,
                } => {
                    if block.is_some() && !mt {
                        return None;
                    }
                    let d = hd / 32;
                    if !hd.is_multiple_of(32) || !matches!(d, 2 | 4 | 8 | 16) || nkv == 0 || !nh.is_multiple_of(nkv) {
                        return None;
                    }
                    if g.kv.get(kv) != Some(&(nkv, hd)) {
                        return None;
                    }
                    part_floats = part_floats.max(nh * ATTN_MAX_SPLIT * (hd + 2));
                    // Query heads per threadgroup: as many of a key head's as fit (G * D <= 16; over
                    // half caches G * D <= 64, at most 4 for heads of 256 and 512: fewer
                    // threadgroups reading the same rows, `dec_attn_bench` 16 x 512 with 2 key
                    // heads at 32k positions 1159 -> 620 us, 16 x 256 with 4 358 -> 308 us).
                    let rep = nh / nkv;
                    let fit = if kv_half[kv] || kv_q8[kv] { 64 } else { 16 };
                    let grp = [8, 4, 2, 1]
                        .into_iter()
                        .find(|&g| rep.is_multiple_of(g) && g * d <= fit && (g < 8 || d <= 2))
                        .unwrap_or(1);
                    let kt = kv_kt(kv_half[kv], kv_q8[kv]);
                    let narrow = [1, 2].map(|n| (n < grp).then(|| self.named_pipeline(&format!("dec_attn_{kt}{d}_{n}"))).flatten());
                    let v = Attv::new(self, kt, d, grp, &narrow);
                    if v.is_some() {
                        part_floats = part_floats.max(nh * ATTN_MAX_SPLIT * (hd + 2) + ATTV_CNT);
                    }
                    emit.push(MOp::Attn {
                        grp,
                        pipe: self.named_pipeline(&format!("dec_attn_{kt}{d}_{grp}"))?,
                        narrow,
                        combine: self.named_pipeline("dec_attn_combine")?,
                        hd: hd as u32,
                        q: byte(q),
                        out: byte(out),
                        kv,
                        gate: gate.map(|(v, _)| boff[v.buf]),
                        window,
                        p: AttnParams {
                            nh: nh as u32,
                            nkv: nkv as u32,
                            len: 0,
                            lo: 0,
                            scale,
                            has_gate: gate.is_some() as u32,
                            g_stride: gate.map_or(0, |(_, s)| s as u32),
                            g_off: gate.map_or(0, |(v, _)| v.off as u32),
                            nsplit: 1,
                            chunk: 0,
                            _p: [0; 2],
                        },
                        threads: 256,
                        t: mt.then(|| (ts(q) * 4, ts(out) * 4, gate.map_or(0, |(v, _)| ts(v) * 4))),
                        block,
                        sel: None,
                        rope: None,
                        v,
                    });
                    let mut r = vec![rng(q, nh * hd), (KV_RES + kv, 0, usize::MAX)];
                    if let Some((v, s)) = gate {
                        r.push(rng(v, nh * s));
                    }
                    (r, vec![rng(out, nh * hd)])
                }
            };
            let (mut r, mut w) = (r, w);
            // One-token plans: a QkRope alone in the stage before an Attn reading its queries
            // goes into it (its reads and writes become the Attn's; the stage had only them).
            if !mt
                && dec_attn_rope()
                && let [
                    MOp::Attn {
                        q,
                        kv,
                        p: ap,
                        hd,
                        t: None,
                        block: None,
                        sel: None,
                        rope: rope @ None,
                        grp,
                        narrow,
                        v: av,
                        ..
                    },
                ] = &mut emit[..]
                && let [
                    ..,
                    MOp::Barrier,
                    MOp::QkRope {
                        qkv: rq,
                        qo: rqo,
                        kv: rkv,
                        qn: rqn,
                        kn: rkn,
                        p: rp,
                        half: None,
                        cs: rcs,
                        t: None,
                        ..
                    },
                ] = &ops[..]
                && *rqo == *q
                && *rkv == *kv
                && rp.nh == ap.nh
                && rp.hd == *hd
                && (rp.nkv == 0 || rp.nkv == ap.nkv)
                && let Some((qk_r, qk_w)) = last_qk.take()
            {
                let d = *hd / 32;
                let kt = kv_kt(kv_half[*kv], kv_q8[*kv]);
                let fused = (|| -> Option<AttnRope> {
                    let nw = [1, 2].map(|n| {
                        if n < *grp {
                            self.named_pipeline(&format!("dec_attnr_{kt}{d}_{n}"))
                        } else {
                            None
                        }
                    });
                    if nw.iter().zip(narrow.iter()).any(|(a, b)| a.is_some() != b.is_some()) {
                        return None;
                    }
                    Some(AttnRope {
                        pipe: self.named_pipeline(&format!("dec_attnr_{kt}{d}_{grp}"))?,
                        narrow: nw,
                        qkv: *rq,
                        qo: *rqo,
                        qn: *rqn,
                        kn: *rkn,
                        p: *rp,
                        cs: *rcs,
                    })
                })();
                if let Some(f) = fused {
                    if let Some(a) = av.as_mut()
                        && a.with_rope(self, kt, d as usize, *grp).is_none()
                    {
                        *av = None;
                    }
                    *rope = Some(Box::new(f));
                    ops.pop();
                    rd.clear();
                    wr.clear();
                    r.extend(qk_r);
                    w.extend(qk_w);
                }
            }
            last_qk = matches!(emit.last(), Some(MOp::QkRope { .. })).then(|| (r.clone(), w.clone()));
            // A shared expert's down rows beside the routed experts' pair kernel, before their
            // sums (`dec_moe_fuse`): no stage of their own.
            if moe[i] & MOE_SIDE != 0 && matches!(*op, Op::Linear { .. }) {
                let store = moe[i] & MOE_STORE != 0;
                // (A one-token matvec, or in a multi-token plan any: `encode_multi` takes it.)
                let ok = matches!(
                    &emit[..],
                    [MOp::Mv {
                        mode: MvMode::AddGated | MvMode::Add,
                        t,
                        ..
                    }] if mt || t.is_none()
                ) && matches!(ops.last(), Some(MOp::Experts { side: None, .. }));
                if ok {
                    let mut mv = emit.pop()?;
                    // Experts that stored: the down rows store (raw, if gated: the sums gate
                    // them as AddGated did), the sums add.
                    let mut gated = None;
                    if let (MOp::Mv { mode, gate, t, each, .. }, true) = (&mut mv, store) {
                        if *mode == MvMode::AddGated {
                            // (The gate's token stride in bytes.)
                            let gs = match t {
                                Some((.., sg)) => *sg as usize * 4,
                                None => each.2,
                            };
                            gated = Some((*gate, gs));
                        }
                        *mode = MvMode::Store;
                    }
                    if let Some(MOp::Experts { side, add, sum_gate, .. }) = ops.last_mut() {
                        *side = Some(Box::new(mv));
                        *add |= store;
                        *sum_gate = gated;
                    }
                    rd.extend(r);
                    wr.extend(w);
                    continue;
                }
                // (The experts adding: the down rows must add first. Not reached: a one-token
                // Linear is one matvec.)
                if !store {
                    return None;
                }
            }
            // A barrier when this op touches what earlier ones of the stage wrote, or writes what
            // they read.
            // A K-quant matvec of a multi-token decode plan among an attention's query, key and
            // value projections (the Linears right before a QkRope; see `dec_kbar`).
            let kmv = kbar > 0
                && matches!(emit[..], [MOp::Mv { t: Some(_), .. }])
                && matches!(*op, Op::Linear { ref w, .. } if matches!(
                    MvFmt::of(w),
                    Some(MvFmt::Gguf(GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K))
                ))
                && matches!(g.ops[i..].iter().find(|o| !matches!(o, Op::Linear { .. })), Some(Op::QkRope { .. }));
            if overlaps(&r, &wr) || overlaps(&w, &wr) || overlaps(&w, &rd) {
                ops.push(MOp::Barrier);
                rd.clear();
                wr.clear();
            } else if kmv && last_kmv {
                ops.push(MOp::BarrierFrom(kbar));
            }
            last_kmv = kmv;
            if let Some((b, o, n)) = xh_of
                && overlaps(&w, &[rng(View { buf: b, off: o }, n)])
            {
                xh_of = None;
            }
            if xh_next.is_some() {
                xh_of = xh_next;
            }
            if pf {
                group_reads.push((ops.len(), r.clone()));
                if let Some(f) = fused_out {
                    let at = emit.iter().position(|o| {
                        matches!(
                            o,
                            MOp::NormHalf { .. } | MOp::GluHalf { .. } | MOp::AddNormHalf { .. } | MOp::PfMoeTail { .. }
                        )
                    });
                    fused_rows.extend(at.map(|j| (ops.len() + j, f)));
                }
            }
            if pf {
                // (The routed experts' staging is one more resource.)
                let mut gr = (r.clone(), w.clone());
                if emit.iter().any(|o| matches!(o, MOp::PfExperts(..))) {
                    gr.0.push((PF_RES + 2, 0, usize::MAX));
                    gr.1.push((PF_RES + 2, 0, usize::MAX));
                }
                pf_groups.push((ops.len(), ops.len() + emit.len(), gr.0, gr.1));
            }
            ops.extend(emit);
            if let Some((w, w2)) = smv {
                streamed.push(StreamedMv { mop: ops.len() - 1, w, w2 });
            }
            if let Some(mut x) = sxp {
                x.mop = ops.len() - 1;
                experts.push(x);
            }
            rd.extend(r);
            wr.extend(w);
        }
        if head_from == usize::MAX {
            head_from = ops.len();
        }
        // A fused conversion's f32 rows that no later op and not the host reads are not stored.
        {
            let mut host: Vec<Range> = vec![rng(g.hidden, g.n_hidden)];
            host.extend(g.logits.map(|(v, n)| rng(v, n)));
            host.extend(g.capture.map(|(v, n)| rng(v, n)));
            host.extend(g.input2.map(|(v, n)| rng(v, n)));
            for &(j, f) in &fused_rows {
                let f = [f];
                if overlaps(&host, &f) || group_reads.iter().any(|(i, r)| *i > j && overlaps(r, &f)) {
                    continue;
                }
                match &mut ops[j] {
                    MOp::NormHalf { p, .. } => p._p = 1,
                    MOp::GluHalf { ts, .. } | MOp::AddNormHalf { ts, .. } | MOp::PfMoeTail { ts, .. } => ts[3] = 1,
                    _ => {}
                }
            }
        }
        // Streaming units: every streamed matvec must lie in a unit that is not resident.
        let mut units: Vec<PlanUnit> = Vec::new();
        if !streamed.is_empty() || !experts.is_empty() {
            let gate = g.gate.as_ref()?;
            for &(op, u) in &g.units {
                let start = op_mop.get(op).copied().unwrap_or(ops.len());
                if units.last().is_some_and(|l| l.start > start) {
                    return None;
                }
                units.push(PlanUnit {
                    start,
                    unit: u,
                    spans: (!gate.resident(u)).then(|| gate.spans(u)),
                });
            }
            for sm in &streamed {
                let k = units.partition_point(|u| u.start <= sm.mop);
                let spans = k.checked_sub(1).and_then(|k| units[k].spans.as_ref())?;
                for a in std::iter::once(&sm.w).chain(&sm.w2).flat_map(|a| a.iter()).filter(|&&a| a != 0) {
                    if !spans.iter().any(|&(s, l)| *a >= s && *a < s + l) {
                        return None;
                    }
                }
            }
        }
        // Prefill: the routed experts' staging, sized for the most rows a layer can gather (each
        // used expert's rows padded to whole tiles).
        let pf_state = if pf {
            let (mut h, mut mi, mut k, mut ne) = (0, 0, 0, 0);
            for x in &pf_experts {
                (h, mi, k, ne) = (h.max(x.h), mi.max(x.inter), k.max(x.k), ne.max(x.n_exp));
            }
            let max_rows = tokens * k + ne.min(tokens * k) * 15;
            let max_tiles = max_rows / 16 + 1;
            let sizes = [
                max_rows * 4,
                // Three classes of tiles (the device routing keeps them apart).
                3 * max_tiles * 16,
                tokens * k.max(1) * 8,
                max_rows * h * 2,
                (max_rows + 128) * 4,
                max_rows * 2 * mi * 4,
                max_rows * mi * 2,
                (max_rows + 128) * 4,
                max_rows * h * 4,
                // LoRA updates: each row's expert, the low-rank scratch.
                max_rows * 4,
                max_rows * pf_experts.iter().filter_map(|x| x.lora.as_ref()).map(|l| l.r).max().unwrap_or(0) * 4,
                // The device routing's indirect dispatch sizes.
                PF_ROUTE_ARGS * 4,
            ];
            let mut st = [0usize; 12];
            let mut sz = 0;
            for (o, n) in st.iter_mut().zip(sizes) {
                *o = sz;
                sz += n.max(16).next_multiple_of(256);
            }
            let new_len: MsgNewBufLen = self.o.msg_send();
            let stage = unsafe { new_len(self.device, self.sels.new_buffer_len, sz, 0) };
            if stage.is_null() {
                return None;
            }
            // Routing on the device (no stop for the host at each MoE layer) unless an expert
            // layer has LoRA updates (their grids follow the rows) or routes are being recorded.
            let route = (!pf_experts.is_empty()
                && pf_experts.iter().all(|x| x.lora.is_none() && x.n_exp <= 1024 && x.k <= 16)
                && std::env::var_os("OXINFER_PF_ROUTES").is_none()
                && std::env::var("OXINFER_PF_GPU_ROUTE").map_or(true, |v| v != "0"))
            .then(|| self.named_pipeline("pf_route"))
            .flatten();
            Some(PfState {
                xh: pf_xh,
                rs: pf_rs,
                tmp: pf_tmp,
                route,
                experts: pf_experts,
                stage,
                st,
                max_rows,
                max_tiles,
            })
        } else {
            None
        };
        let _ = pf_tmp_n;
        if let Some(pfs) = pf_state.as_ref().filter(|_| pf_reorder()) {
            // (The head, if any, follows its barrier.)
            let cut = if head_from < ops.len() { head_from - 1 } else { ops.len() };
            let split = |x: usize| match &pfs.experts[x] {
                e if pfs.route.is_none() || e.lora.is_some() => 0,
                e if e.combine => 6,
                _ => 5,
            };
            (ops, head_from) = pf_schedule(std::mem::take(&mut ops), &pf_groups, cut, head_from, split);
        }
        // Split-attention partials after the activations (a region per token).
        let part = total;
        let part_stride = (part_floats * 4).next_multiple_of(256);
        total += part_stride * tokens;
        let new_len: MsgNewBufLen = self.o.msg_send();
        if !pf && std::env::var("OXINFER_GPU_PLAN_DEBUG").is_ok_and(|v| v == "dec") {
            // The one-token plan's ops in order (`|`: a barrier), kinds as `OXINFER_DEC_ONLY`
            // names them, matvecs with their shape and format.
            let line: Vec<String> = ops
                .iter()
                .map(|o| match o {
                    MOp::Barrier => "|".into(),
                    MOp::Mv { w, w2, .. } => {
                        format!(
                            "mv{}x{}:{}{}",
                            w.n_out,
                            w.n_in,
                            w.fmt.name(),
                            if w2.is_some() { "(pair)" } else { "" }
                        )
                    }
                    MOp::Experts {
                        h, inter, k, route, side, ..
                    } => format!(
                        "experts({k}x{inter}x{h}{}{})",
                        if route.is_some() { "+topk" } else { "" },
                        if side.is_some() { "+shared down" } else { "" }
                    ),
                    o => dec_only_kind(o).into(),
                })
                .collect();
            eprintln!(
                "[decode plan: {} ops, {} barriers: {}]",
                ops.len(),
                ops.iter().filter(|o| matches!(o, MOp::Barrier)).count(),
                line.join(" ")
            );
        }
        if pf && std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[prefill plan: {tokens} tokens, arena {:.2} GB, expert staging {:.2} GB]",
                total as f64 / 1e9,
                pf_state.as_ref().map_or(0, |p| p.st[8] + p.max_rows * 4 * 2560) as f64 / 1e9
            );
            let all = std::env::var("OXINFER_GPU_PLAN_DEBUG").is_ok_and(|v| v == "all");
            let line: Vec<String> = ops
                .iter()
                .take(if all { usize::MAX } else { 48 })
                .map(|o| match o {
                    MOp::Barrier => "|".into(),
                    MOp::Norm { x, out, .. } => format!("norm({x}->{out})"),
                    MOp::XHalf { x, .. } => format!("xh({x})"),
                    MOp::Gemm { n_out, y, add, split, .. } => {
                        format!(
                            "gemm{n_out}{}(->{y}{})",
                            if split.is_some() { "k" } else { "" },
                            if *add { "+" } else { "" }
                        )
                    }
                    MOp::Glu { out, .. } => format!("glu(->{out})"),
                    MOp::QkRope { .. } => "qkrope".into(),
                    MOp::PfFlash { .. } => "flash".into(),
                    MOp::PfKvHalf { .. } => "kvh".into(),
                    MOp::NormHalf { out, p, .. } => format!("normh(->{out}{})", if p._p != 0 { " half only" } else { "" }),
                    MOp::GluHalf { out, ts, .. } => format!("gluh(->{out}{})", if ts[3] != 0 { " half only" } else { "" }),
                    MOp::AddNormHalf { out, ts, .. } => format!("addnormh(->{out}{})", if ts[3] != 0 { " half only" } else { "" }),
                    MOp::AddNorm { .. } => "addnorm".into(),
                    _ => "?".into(),
                })
                .collect();
            eprintln!("[prefill plan ops: {}]", line.join(" "));
        }
        // Greedy chains (`MetalPlan::greedy`): the token tables where the device reads them, the
        // token slots and the argmax's partials (one-token plans without streamed weights or
        // interventions).
        let chain = match (g.embed, g.logits) {
            (Some((table, scale)), Some((lv, vocab))) if !mt && g.gate.is_none() && g.params.is_none() => (|| -> Option<ChainDev> {
                let ni = if g.n_input > 0 { g.n_input } else { g.n_hidden };
                let mut emb = vec![self.embed_params(table, ni, scale, byte(g.input) / 4, &mut shared, &mut indirect)?];
                match (g.input2, g.embed2) {
                    (Some((v, n)), Some(t2)) => emb.push(self.embed_params(t2, n, 1.0, byte(v) / 4, &mut shared, &mut indirect)?),
                    (None, None) => {}
                    _ => return None,
                }
                let (embed, amax_part, amax_fin, copy) = (
                    self.named_pipeline("dec_embed")?,
                    self.named_pipeline("dec_amax_part")?,
                    self.named_pipeline("dec_amax_fin")?,
                    self.named_pipeline("dec_copy")?,
                );
                let tok = total / 4;
                total += 256;
                let part = total / 4;
                // A draw scans up to 1024 partials of 256 logits each. The
                // two uniform and overflow slots fit beside the two token IDs.
                let sample = (1..=1024 * 256).contains(&vocab) && crate::sampler::device_sampling_enabled();
                let block = if sample { 256 } else { 1024 };
                total += (2 * vocab.div_ceil(block) * 4).next_multiple_of(256);
                let sampling = sample.then(|| {
                    let seen = total / 4;
                    let rows = seen + vocab.div_ceil(32);
                    total = ((rows + 2 * vocab) * 4).next_multiple_of(256);
                    (seen, rows)
                });
                let cap = g.capture.map(|(_, n)| {
                    let o = total;
                    total += (2 * n * 4).next_multiple_of(256);
                    o
                });
                let new_len: MsgNewBufLen = self.o.msg_send();
                let (mut alt, mut alt2) = (Vec::with_capacity(g.states.len()), Vec::with_capacity(g.states.len()));
                for &n in &g.states {
                    for copy in [&mut alt, &mut alt2] {
                        let b = unsafe { new_len(self.device, self.sels.new_buffer_len, (n * 4).max(16), 0) };
                        if b.is_null() {
                            return None;
                        }
                        owned.push(b);
                        copy.push(b);
                    }
                }
                Some(ChainDev {
                    embed,
                    amax_part,
                    amax_fin,
                    copy,
                    emb,
                    tok,
                    part,
                    sampling,
                    logits: (byte(lv) / 4, vocab),
                    alt,
                    alt2,
                    cap,
                })
            })(),
            _ => None,
        };
        let arena = unsafe { new_len(self.device, self.sels.new_buffer_len, total.max(256), 0) };
        if arena.is_null() {
            return None;
        }
        consts.push(0.0);
        let copy: MsgNewBufBytes = self.o.msg_send();
        let cbuf = unsafe {
            copy(
                self.device,
                self.sels.new_buffer_bytes,
                consts.as_ptr() as *const c_void,
                consts.len() * 4,
                0,
            )
        };
        if cbuf.is_null() {
            unsafe { (f.void)(arena, f.s_release) };
            return None;
        }
        for op in &mut ops {
            if let MOp::Mv { w, .. } = op
                && w.data.is_null()
            {
                (w.data, w.scales, w.offs) = (cbuf, cbuf, cbuf);
            }
        }
        if let Some(r) = &self.residency
            && !indirect.is_empty()
        {
            r.update(&indirect, true);
        }
        Some(MetalPlan {
            be: self,
            arena,
            consts: cbuf,
            part,
            owned,
            shared,
            indirect,
            ops,
            head_from,
            input: byte(g.input),
            n_input: if g.n_input > 0 { g.n_input } else { g.n_hidden },
            hidden: (byte(g.hidden), g.n_hidden),
            logits: g.logits.map(|(v, n)| (byte(v), n)),
            tokens,
            strides: [
                ts(g.input) * 4,
                ts(g.hidden) * 4,
                g.logits.map_or(0, |(v, _)| ts(v) * 4),
                g.input2.map_or(0, |(v, _)| ts(v) * 4),
                g.capture.map_or(0, |(v, _)| ts(v) * 4),
            ],
            rope_off,
            part_stride,
            capture: g.capture.map(|(v, n)| (byte(v), n)),
            kv: g.kv.clone(),
            kv_half,
            kv_q8,
            ring: crate::gpu::decode::kv_rings(g, ring_slack(tokens)),
            kv_window: (0..g.kv.len()).map(|i| g.kv_window.get(i).copied().unwrap_or(0)).collect(),
            rope_halves: g.rope_halves.clone(),
            input2: g.input2.map(|(v, n)| (byte(v), n)),
            states: g.states.clone(),
            params: g.params.map(|((h, hn), (c, cn))| ((byte(h), hn), (byte(c), cn))),
            params_key: AtomicU64::new(0),
            strengths: (str_off, g.strengths.clone()),
            lock: Mutex::new(()),
            id: layout_id(g),
            gate: if streamed.is_empty() && experts.is_empty() {
                None
            } else {
                // The GPU maps the streamed pages itself as it wires them.
                if !streamed.is_empty()
                    && let Some(gt) = &g.gate
                {
                    gt.device_reads(true);
                }
                g.gate.as_ref().map(|gt| {
                    gt.weak().unwrap_or_else(|| {
                        let gt = gt.clone();
                        Box::new(move || Some(gt.clone()))
                    })
                })
            },
            streamed,
            experts,
            units,
            max_len,
            pf: pf_state,
            chain,
            f,
        })
    }
}

impl MetalBackend {
    /// [`EmbP`] of a token table of `n` columns (its memory wrapped into `shared` / `indirect`),
    /// writing rows times `scale` to arena float offset `out`; None for the tables the device
    /// does not read (`dec_embed`'s kinds).
    fn embed_params(
        &self,
        t: &crate::model::Table,
        n: usize,
        scale: f32,
        out: usize,
        shared: &mut Vec<Id>,
        indirect: &mut Vec<Id>,
    ) -> Option<EmbP> {
        use crate::model::Table;
        use crate::safetensors::TablePart;
        if n == 0 || !n.is_multiple_of(32) || n > u32::MAX as usize {
            return None;
        }
        let mut wrap = |p: *const u8, len: usize| -> Option<u64> {
            if len == 0 {
                return None;
            }
            let (id, a) = self.wrap_shared(p, len)?;
            shared.push(id);
            indirect.push(id);
            Some(a)
        };
        let mut e = EmbP {
            n: n as u32,
            out: out as u32,
            scale,
            ..Default::default()
        };
        match t {
            Table::Bf16(w) => {
                if !w.len().is_multiple_of(n) {
                    return None;
                }
                e.kind = 2;
                e.rb = (2 * n) as u32;
                e.q = wrap(w.as_ptr() as *const u8, w.len() * 2)?;
            }
            // NVFP4 with its tensor's one factor (Muse Glimmer's NVFP4 release).
            Table::Gguf(m) if m.kind == GgmlType::NVFP4 => {
                if m.x4 || m.n_in != n || !n.is_multiple_of(64) || !super::fp8_ok(m) {
                    return None;
                }
                e.kind = 12;
                e.bits = m.block_scales.as_ref()?.get(0).to_bits();
                e.rb = m.row_bytes() as u32;
                e.q = wrap(m.data.as_ptr(), m.data.len())?;
            }
            Table::Gguf(m) => {
                if m.x4 || m.block_scales.is_some() || m.n_in != n {
                    return None;
                }
                e.kind = match m.kind {
                    GgmlType::F32 => 0,
                    GgmlType::F16 => 1,
                    GgmlType::BF16 => 2,
                    GgmlType::Q8_0 => 3,
                    GgmlType::Q4_0 => 4,
                    GgmlType::Q4_1 => 5,
                    GgmlType::Q5_0 => 6,
                    GgmlType::Q5_1 => 7,
                    GgmlType::Q2_K => 8,
                    GgmlType::Q4_K => 9,
                    GgmlType::Q5_K => 10,
                    GgmlType::Q6_K => 11,
                    GgmlType::IQ2_XXS => 13,
                    GgmlType::IQ2_S => 14,
                    _ => return None,
                };
                e.rb = m.row_bytes() as u32;
                e.q = wrap(m.data.as_ptr(), m.data.len())?;
            }
            Table::Q8(m) => {
                if m.n_in != n || !(m.scales.as_ptr() as usize).is_multiple_of(4) {
                    return None;
                }
                e.kind = 20;
                e.q = wrap(m.q.as_ptr() as *const u8, m.q.len())?;
                e.s = wrap(m.scales.as_ptr() as *const u8, m.scales.len() * 4)?;
            }
            Table::Q4(m) => {
                if m.n_in != n || !(m.scales.as_ptr() as usize).is_multiple_of(2) {
                    return None;
                }
                e.kind = 21;
                e.q = wrap(m.q.as_ptr(), m.q.len())?;
                e.s = wrap(m.scales.as_ptr() as *const u8, m.scales.len() * 2)?;
                if let Some(o) = &m.offsets {
                    if o.group == 0
                        || !o.group.is_multiple_of(32)
                        || !n.is_multiple_of(o.group)
                        || !(o.v.as_ptr() as usize).is_multiple_of(2)
                    {
                        return None;
                    }
                    e.o = wrap(o.v.as_ptr() as *const u8, o.v.len() * 2)?;
                    e.group = o.group as u32;
                }
            }
            Table::Mlx {
                parts: [TablePart::Mem(d), TablePart::Mem(sc), TablePart::Mem(bi)],
                q,
            } => {
                let aligned = (d.as_ptr() as usize).is_multiple_of(4)
                    && (sc.as_ptr() as usize).is_multiple_of(2)
                    && (bi.as_ptr() as usize).is_multiple_of(2);
                // The device table kernel reads both affine terms as BF16.
                if q.half.contains(&true)
                    || !matches!(q.bits, 2 | 4 | 8)
                    || q.group == 0
                    || !q.group.is_multiple_of(32)
                    || !n.is_multiple_of(q.group)
                    || !aligned
                {
                    return None;
                }
                e.kind = 22;
                e.bits = q.bits as u32;
                e.group = q.group as u32;
                e.q = wrap(d.as_ptr(), d.len())?;
                e.s = wrap(sc.as_ptr(), sc.len())?;
                e.o = wrap(bi.as_ptr(), bi.len())?;
            }
            _ => return None,
        }
        Some(e)
    }

    /// Address tables of the experts of an MoE layer: entry e = (data, scales, affine offsets,
    /// unused) GPU addresses of expert e. The experts' memory is wrapped in a few buffers (adjacent
    /// regions merged: experts are usually slices of one tensor), added to `owned` and `indirect`.
    /// Returns the tables (gate or fused gate/up, up, down), whether gate/up are fused, the
    /// (row bytes or groups, blocks per group) parameters of gate/up and of down, and their formats.
    ///
    /// `tiles`: GGUF experts may be read from tiled copies instead (`tiled_experts`, shared by the
    /// plans of a model, as decided by [`crate::gpu::expert_tiles`]): the tables then point at
    /// the copies and the row bytes carry [`super::GG_TILED`]. When every projection has its
    /// copy, the checkpoint's experts are let go: their wraps are released (unless another plan
    /// still reads them) and their pages, if mapped from the file, dropped from memory, so that
    /// the experts take their memory once.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn expert_tables(
        &self,
        ex: &crate::gpu::decode::Experts,
        owned: &mut Vec<Id>,
        shared: &mut Vec<Id>,
        indirect: &mut Vec<Id>,
        stream: Option<&mut Vec<ExpertAddrs>>,
        tiles: bool,
    ) -> Option<([Id; 3], bool, (u32, u32), (u32, u32), (MvFmt, MvFmt))> {
        let n = ex.gate.len();
        if n == 0 || ex.down.len() != n || ex.up.as_ref().is_some_and(|u| u.len() != n) || ex.k > 64 {
            return None;
        }
        // Ungated squared-ReLU experts (`relu2`): the pair kernels read the one matrix twice (the
        // second read from the caches), through the same table.
        let fused = ex.up.is_none() && !ex.relu2;
        let g_rows = if fused { 2 * ex.inter } else { ex.inter };
        // Format, (gpr, gk) and memory regions (data, scales, offsets) of one weight.
        type Info = (MvFmt, (u32, u32), [Option<(usize, usize)>; 3]);
        let info = |w: &WeightRef, n_out: usize, n_in: usize| -> Option<Info> {
            fn span<T>(v: &[T]) -> Option<(usize, usize)> {
                Some((v.as_ptr() as usize, std::mem::size_of_val(v)))
            }
            let fmt = MvFmt::of(w)?;
            if !n_in.is_multiple_of(fmt.chunk()) || !n_in.is_multiple_of(32) {
                return None;
            }
            Some(match w {
                WeightRef::Bf16(v) => (fmt, ((n_in * 2) as u32, 0), [span(v), None, None]),
                WeightRef::Q8(m) => (fmt, (0, 0), [span(&m.q[..]), span(&m.scales[..]), None]),
                WeightRef::Q4(m) => {
                    let q = match &m.offsets {
                        Some(o) => ((n_in / o.group) as u32, (o.group / 32) as u32),
                        None => (0, 0),
                    };
                    (
                        fmt,
                        q,
                        [span(&m.q[..]), span(&m.scales[..]), m.offsets.as_ref().and_then(|o| span(&o.v[..]))],
                    )
                }
                WeightRef::Gguf(g) => {
                    if g.n_out != n_out || g.n_in != n_in {
                        return None;
                    }
                    (fmt, (g.row_bytes() as u32, 0), [span(&g.data[..]), None, None])
                }
            })
        };
        let lists: [(&[WeightRef], usize, usize); 3] = [
            (&ex.gate, g_rows, ex.h),
            (ex.up.as_deref().unwrap_or(&[]), ex.inter, ex.h),
            (&ex.down, ex.h, ex.inter),
        ];
        let mut infos: Vec<Vec<Info>> = Vec::new();
        for (ws, n_out, n_in) in lists {
            let v = ws.iter().map(|w| info(w, n_out, n_in)).collect::<Option<Vec<_>>>()?;
            if v.iter().any(|i| i.0 != v[0].0 || i.1 != v[0].1) {
                return None; // one kernel per projection
            }
            infos.push(v);
        }
        if !fused && !ex.relu2 && (infos[1][0].0 != infos[0][0].0 || infos[1][0].1 != infos[0][0].1) {
            return None; // gate and up share the pair kernel
        }
        if let Some(addrs) = stream {
            // Streamed experts: empty tables, filled per step with the chosen experts' wraps.
            let new_len: MsgNewBufLen = self.o.msg_send();
            let mut tabs = [std::ptr::null_mut(); 3];
            for (t, v) in tabs.iter_mut().zip(&infos) {
                if v.is_empty() {
                    continue;
                }
                *t = unsafe { new_len(self.device, self.sels.new_buffer_len, v.len() * 32, 0) };
                if t.is_null() {
                    return None;
                }
                owned.push(*t);
            }
            if fused || ex.relu2 {
                tabs[1] = tabs[0];
            }
            addrs.clear();
            for e in 0..n {
                let mut a = [[0usize; 3]; 3];
                for (j, v) in infos.iter().enumerate() {
                    if let Some(i) = v.get(e) {
                        for (q, r) in i.2.iter().enumerate() {
                            a[j][q] = r.map_or(0, |r| r.0);
                        }
                    }
                }
                addrs.push(a);
            }
            return Some((tabs, fused, infos[0][0].1, infos[2][0].1, (infos[0][0].0, infos[2][0].0)));
        }
        // Tiled copies another plan of the model made already: the tables point at them, and the
        // checkpoint's experts (given back by then) are not wrapped again.
        let tileable = |j: usize| infos[j].first().is_some_and(|i| i.0.tiled_kernel_types().is_some());
        if tiles && (0..3).all(|j| infos[j].is_empty() || tileable(j)) {
            let mode = crate::gpu::expert_tiles();
            let hits: Vec<Option<(Id, u64, usize)>> = lists
                .iter()
                .map(|&(ws, n_out, n_in)| {
                    if ws.is_empty() {
                        None
                    } else {
                        self.tiled_shared(ws, n_out, n_in, mode)
                    }
                })
                .collect();
            if lists.iter().zip(&hits).all(|(l, h)| l.0.is_empty() || h.is_some()) {
                let copy: MsgNewBufBytes = self.o.msg_send();
                let mut tabs = [std::ptr::null_mut(); 3];
                for (t, h) in tabs.iter_mut().zip(&hits) {
                    let Some((id, base, mb)) = *h else { continue };
                    shared.push(id);
                    indirect.push(id);
                    let tab: Vec<[u64; 4]> = (0..n)
                        .map(|e| {
                            let a = base + (e * mb) as u64;
                            [a, a, a, 0]
                        })
                        .collect();
                    *t = unsafe {
                        copy(
                            self.device,
                            self.sels.new_buffer_bytes,
                            tab.as_ptr() as *const c_void,
                            tab.len() * 32,
                            0,
                        )
                    };
                    if t.is_null() {
                        return None;
                    }
                    owned.push(*t);
                }
                if fused || ex.relu2 {
                    tabs[1] = tabs[0];
                }
                let (mut g, mut d) = (infos[0][0].1, infos[2][0].1);
                g.0 |= super::GG_TILED;
                d.0 |= super::GG_TILED;
                return Some((tabs, fused, g, d, (infos[0][0].0, infos[2][0].0)));
            }
            for (id, _, _) in hits.into_iter().flatten() {
                if self.unwrap_shared(id) {
                    let void: MsgVoid = self.o.msg_send();
                    unsafe { void(id, self.sels.release) };
                }
            }
        }
        let mut all: Vec<(usize, usize)> = infos.iter().flatten().flat_map(|i| i.2.iter().flatten().copied()).collect();
        all.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (p, n) in all {
            match spans.last_mut() {
                Some((s, e)) if p <= *e => *e = (*e).max(p + n),
                _ => spans.push((p, p + n)),
            }
        }
        let mut addr = Vec::with_capacity(spans.len());
        let wrapped = (shared.len(), indirect.len());
        for &(s, e) in &spans {
            let (id, a) = self.wrap_shared(s as *const u8, e - s)?;
            addr.push(a);
            shared.push(id);
            indirect.push(id);
        }
        let at = |p: usize| {
            let i = spans.partition_point(|&(s, _)| s <= p) - 1;
            addr[i] + (p - spans[i].0) as u64
        };
        let copy: MsgNewBufBytes = self.o.msg_send();
        let mut tabs = [std::ptr::null_mut(); 3];
        for (t, v) in tabs.iter_mut().zip(&infos) {
            if v.is_empty() {
                continue;
            }
            let tab: Vec<[u64; 4]> = v
                .iter()
                .map(|i| {
                    let d = at(i.2[0].unwrap().0);
                    [d, i.2[1].map_or(d, |r| at(r.0)), i.2[2].map_or(d, |r| at(r.0)), 0]
                })
                .collect();
            *t = unsafe {
                copy(
                    self.device,
                    self.sels.new_buffer_bytes,
                    tab.as_ptr() as *const c_void,
                    tab.len() * 32,
                    0,
                )
            };
            if t.is_null() {
                return None;
            }
            owned.push(*t);
        }
        let (mut g, mut d) = (infos[0][0].1, infos[2][0].1);
        if tiles {
            // Tiled copies of each projection (gate and up both or neither: one pair kernel).
            let src: Vec<Id> = indirect[wrapped.1..].to_vec();
            let mode = crate::gpu::expert_tiles();
            let mut copies: [Option<(Id, u64, usize)>; 3] = [None; 3];
            for (j, &(ws, n_out, n_in)) in lists.iter().enumerate() {
                if ws.is_empty() || infos[j][0].0.tiled_kernel_types().is_none() {
                    continue;
                }
                copies[j] = self.tiled_experts(ws, n_out, n_in, tabs[j], 4, &src, true, mode);
            }
            if !fused && !ex.relu2 && copies[0].is_some() != copies[1].is_some() {
                for c in copies[..2].iter_mut() {
                    if let Some((id, _, _)) = c.take()
                        && self.unwrap_shared(id)
                    {
                        let void: MsgVoid = self.o.msg_send();
                        unsafe { void(id, self.sels.release) };
                    }
                }
            }
            for (j, c) in copies.iter().enumerate() {
                let Some((id, base, mb)) = *c else { continue };
                shared.push(id);
                indirect.push(id);
                // SAFETY: the table (shared storage, not yet in use) holds a [data, scales,
                // offsets, unused] row of u64s per expert.
                let rows = unsafe { std::slice::from_raw_parts_mut(self.contents(tabs[j]) as *mut [u64; 4], n) };
                for (e, r) in rows.iter_mut().enumerate() {
                    let a = base + (e * mb) as u64;
                    *r = [a, a, a, 0];
                }
                if j == 2 {
                    d.0 |= super::GG_TILED;
                } else {
                    g.0 |= super::GG_TILED;
                }
            }
            // Every projection on its copy: the checkpoint's experts go.
            if lists.iter().zip(&copies).all(|(l, c)| l.0.is_empty() || c.is_some()) {
                let ids: Vec<Id> = shared.drain(wrapped.0..wrapped.0 + spans.len()).collect();
                indirect.drain(wrapped.1..wrapped.1 + spans.len());
                for id in ids {
                    if self.unwrap_shared(id) {
                        let void: MsgVoid = self.o.msg_send();
                        unsafe { void(id, self.sels.release) };
                    }
                }
                // (Off the plan's path, once it is built: `release_copied_later`. The bytes stay
                // readable meanwhile.)
                crate::safetensors::release_copied_later(spans);
            }
        }
        if fused || ex.relu2 {
            tabs[1] = tabs[0];
        }
        Some((tabs, fused, g, d, (infos[0][0].0, infos[2][0].0)))
    }
}

impl MetalPlan<'_> {
    /// Brings the device KV copies in line with the host caches (`pos` positions each) and makes
    /// room for `t` more positions.
    fn sync_kv(&self, slot: &mut MetalSlot, kv: &mut [&mut crate::model::LayerCache], pos: usize, t: usize) -> bool {
        let mut grew = false;
        for (i, (m, c)) in slot.kv.iter_mut().zip(kv.iter_mut()).enumerate() {
            let row = self.kv[i].0 * self.kv[i].1;
            if c.len != pos || c.n_kv * c.hd != row {
                return false;
            }
            m.limit = c.limit();
            // A ring's rows of the positions before `hi - ring` hold later ones now.
            if m.ring > 0 {
                m.lo = m.lo.max(m.hi.saturating_sub(m.ring));
            }
            // A truncation (rewind) since the last step invalidates the copy from there on, even
            // if the host cache has grown back past it.
            m.synced = m.synced.min(c.len).min(c.kept);
            // A copy of the other precision (a plan of the same slot built with the other
            // `gpu_kv`) starts over from the host cache.
            let fmt = self.kv_fmt(i);
            if m.fmt != fmt || m.hd != self.kv[i].1 {
                m.synced = 0;
                m.hd = self.kv[i].1;
                if m.cap > 0 && !self.grow_mirror_as(m, row, 0, m.cap, fmt) {
                    return false;
                }
                m.fmt = fmt;
            }
            // A ring's rows: a row per position while the window before the step starts in
            // its first `ring` rows and the step ends in its `2 ring` (no shift), else all.
            let need_rows = match m.ring {
                0 => pos + t,
                r if pos.saturating_sub(self.kv_window[i]) < r && pos + t <= 2 * r => pos + t,
                r => 2 * r,
            };
            if m.cap < need_rows {
                if !self.grow_mirror(m, row, m.synced, need_rows) {
                    return false;
                }
                grew = true;
            }
            if m.ring > 0 {
                // The window's rows before `pos`: when the copy lost some (a cut back past what
                // the ring holds, positions the host computed), all of them again.
                let need = pos.saturating_sub(self.kv_window[i]);
                if m.lo > need || m.synced < need {
                    (m.lo, m.synced) = (need, need);
                }
            }
            if m.synced < c.len {
                let r = m.synced * row..c.len * row;
                if c.is_half() {
                    // (Half rows as they are into a half copy, widened into an f32 one.)
                    let (hk, hv) = c.data_half();
                    unsafe {
                        m.store(&self.f, false, m.synced, row, KvRows::Half(&hk[r.clone()]));
                        m.store(&self.f, true, m.synced, row, KvRows::Half(&hv[r]));
                    }
                } else if c.is_q8() && m.fmt == KvFmt::Q8 {
                    // (q8 host rows as they are into a q8 copy: the host's layout.)
                    let pb = c.n_kv * crate::kv_q8::row_bytes(c.hd);
                    let (hk, hv) = c.data_q8();
                    let r = m.synced * pb..c.len * pb;
                    unsafe {
                        m.store(&self.f, false, m.synced, row, KvRows::Q8(&hk[r.clone()], c.hd));
                        m.store(&self.f, true, m.synced, row, KvRows::Q8(&hv[r], c.hd));
                    }
                } else if c.is_q8() {
                    // (q8 host rows into a copy of another precision: widened.)
                    let (hk, hv) = c.rows_f32(m.synced, c.len);
                    unsafe {
                        m.store(&self.f, false, m.synced, row, KvRows::F32(&hk));
                        m.store(&self.f, true, m.synced, row, KvRows::F32(&hv));
                    }
                } else {
                    let (hk, hv) = c.data();
                    unsafe {
                        m.store(&self.f, false, m.synced, row, KvRows::F32(&hk[r.clone()]));
                        m.store(&self.f, true, m.synced, row, KvRows::F32(&hv[r]));
                    }
                }
                m.synced = c.len;
            }
            c.kept = c.len;
            m.hi = pos + t;
        }
        if grew && trace() {
            let bytes: usize = slot.kv.iter().map(|m| 2 * m.bytes).sum();
            eprintln!("[metal decode: KV copies of {} MB for {} positions]", bytes >> 20, pos + t);
        }
        true
    }
}

impl MetalPlan<'_> {
    /// What the kernels of a pass from position `p0` take from the positions of cache `kv` (a
    /// ring that wraps, `b.2` rows: the multiple of them before the window of `p0`, whose
    /// positions less it are rows of the buffers, `KvMirror::ring`; 0 for the others).
    fn kv_shift(&self, kv: usize, b: &KvB, p0: usize) -> usize {
        match b.2 as usize {
            0 => 0,
            r => p0.saturating_sub(self.kv_window[kv]) / r * r,
        }
    }

    /// Makes room for `need` positions in a device KV copy (rows of `row` floats), keeping its
    /// first `valid` rows.
    fn grow_mirror(&self, m: &mut KvMirror, row: usize, valid: usize, need: usize) -> bool {
        let fmt = m.fmt;
        self.grow_mirror_as(m, row, valid, need, fmt)
    }

    /// How the device holds cache `i`'s rows ([`Self::kv_half`], [`Self::kv_q8`]).
    fn kv_fmt(&self, i: usize) -> KvFmt {
        match (self.kv_half[i], self.kv_q8[i]) {
            (_, true) => KvFmt::Q8,
            (true, _) => KvFmt::F16,
            _ => KvFmt::F32,
        }
    }

    /// [`Self::grow_mirror`] into buffers of rows of `fmt` (`valid` rows are kept only when that
    /// does not change).
    fn grow_mirror_as(&self, m: &mut KvMirror, row: usize, valid: usize, need: usize, fmt: KvFmt) -> bool {
        let be = self.be;
        let new_len: MsgNewBufLen = be.o.msg_send();
        let valid = if fmt == m.fmt { valid } else { 0 };
        // (Bytes a position: f32, half or q8 rows, a multiple of 4.)
        let pb = crate::model::kv_row_bytes(fmt, row / m.hd.max(1), m.hd.max(1));
        // Room for at least one more token (a prompt of a power-of-two length is followed by
        // decoding: no reallocation and copy on its first step), and an eighth more for the
        // decoding after a prompt (not the next power of two: GBs unused at long contexts).
        // At most the context length (`model::kv_grow`); a ring's `2 ring` rows.
        let mut cap = (need + 1 + need / 8).next_multiple_of(256);
        if need <= m.limit {
            cap = cap.min(m.limit);
        }
        if m.ring > 0 {
            cap = cap.min(2 * m.ring);
        }
        let bytes = cap * pb;
        let (k, v, resident) = kv_pool_take(bytes, m.res.as_ref()).unwrap_or_else(|| unsafe {
            (
                new_len(be.device, be.sels.new_buffer_len, bytes, 0),
                new_len(be.device, be.sels.new_buffer_len, bytes, 0),
                false,
            )
        });
        if k.is_null() || v.is_null() {
            for b in [k, v] {
                if !b.is_null() {
                    unsafe { (self.f.void)(b, self.f.s_release) };
                }
            }
            return false;
        }
        if valid > 0 {
            // (Floats a position: half rows of nkv * hd values, hd a multiple of 32, and q8 rows
            // of multiples of 8 bytes are whole floats.)
            let fl = pb / 4;
            let copy = |from: usize, to: usize, n: usize| unsafe {
                for (d, s) in [(k, m.k), (v, m.v)] {
                    let (d, s) = (self.f.contents(d) as *mut f32, self.f.contents(s) as *const f32);
                    super::par_copy(d.add(to * fl), s.add(from * fl), n * fl);
                }
            };
            copy(0, 0, valid);
            // A ring that comes to wrap (its old rows a row per position): rows `s` and `s +
            // ring` both hold the later of positions `s` and `s + ring` the old rows have.
            let r = m.ring;
            if r > 0 && cap >= 2 * r {
                let a = valid.saturating_sub(r);
                if valid.min(r) > a {
                    copy(a, a + r, valid.min(r) - a);
                }
                if valid > r {
                    copy(r, 0, valid - r);
                }
            }
        }
        if let Some(r) = &m.res {
            if !resident {
                r.update(&[k, v], true);
            }
            if !m.k.is_null() && !m.v.is_null() {
                r.update(&[m.k, m.v], false);
            }
        }
        for b in [m.k, m.v] {
            if !b.is_null() {
                unsafe { (self.f.void)(b, self.f.s_release) };
            }
        }
        (m.k, m.v, m.cap, m.bytes, m.fmt) = (k, v, cap, bytes, fmt);
        true
    }

    /// The plan's state in `slot` (made empty when the slot held another plan's).
    fn slot_of<'s>(&self, slot: &'s mut Slot) -> &'s mut MetalSlot {
        let fresh = !matches!(slot.0.as_ref().and_then(|b| b.downcast_ref::<MetalSlot>()), Some(m) if m.plan == self.id);
        if fresh {
            let release = (self.f.void, self.f.s_release);
            slot.0 = Some(Box::new(MetalSlot {
                plan: self.id,
                kv: self
                    .ring
                    .iter()
                    .zip(&self.kv)
                    .map(|(&ring, &(_, hd))| KvMirror {
                        k: std::ptr::null_mut(),
                        v: std::ptr::null_mut(),
                        cap: 0,
                        synced: 0,
                        ring,
                        lo: 0,
                        hi: 0,
                        limit: usize::MAX,
                        bytes: 0,
                        fmt: KvFmt::F32,
                        hd,
                        res: self.be.residency.clone(),
                        release,
                    })
                    .collect(),
                states: Vec::new(),
                spare: Vec::new(),
                failed: false,
                release,
            }));
        }
        slot.0.as_mut().unwrap().downcast_mut::<MetalSlot>().unwrap()
    }

    /// Wraps the host recurrent states as device buffers (in place; re-wrapped only when one
    /// moved). False if one cannot be wrapped without a copy. A state that is the buffer the
    /// slot holds as its spare (the session exchanged the two after a step that wrote the new
    /// states aside, [`Self::wrap_spare`]) takes that wrap, and the spare the state's.
    fn wrap_states(&self, slot: &mut MetalSlot, states: &[&mut [f32]]) -> bool {
        slot.states.resize_with(states.len(), || (0, 0, None));
        for (i, st) in states.iter().enumerate() {
            let a = st.as_ptr() as usize;
            if slot.states[i].0 != a && slot.spare.get(i).is_some_and(|sp| sp.0 == a && sp.2.is_some()) {
                std::mem::swap(&mut slot.states[i], &mut slot.spare[i]);
            }
        }
        self.wrap_into(&mut slot.states, states)
    }

    /// Wraps the session's spare recurrent states (after [`Self::wrap_states`] of the states
    /// themselves).
    fn wrap_spare(&self, slot: &mut MetalSlot, spare: &[&mut [f32]]) -> bool {
        slot.spare.resize_with(spare.len(), || (0, 0, None));
        self.wrap_into(&mut slot.spare, spare)
    }

    fn wrap_into(&self, wraps: &mut [(usize, usize, Option<Buf>)], states: &[&mut [f32]]) -> bool {
        for ((addr, len, buf), st) in wraps.iter_mut().zip(states) {
            let (a, l) = (st.as_ptr() as usize, st.len() * 4);
            if *addr == a && *len == l && buf.is_some() {
                continue;
            }
            if let Some(b) = buf.take() {
                unsafe { (self.f.void)(b.id, self.f.s_release) };
            }
            (*addr, *len) = (0, 0);
            let Some(b) = self.be.wrap(st.as_ptr() as *const u8, l) else {
                return false;
            };
            // A copy would leave the host state behind.
            if self.f.contents(b.id) as usize + b.offset_bytes != a {
                unsafe { (self.f.void)(b.id, self.f.s_release) };
                return false;
            }
            (*addr, *len, *buf) = (a, l, Some(b));
        }
        true
    }
}

use crate::gpu::decode::states_aside;

impl MetalPlan<'_> {
    /// Encodes an `MOp::HcPostNorm` for `t` tokens (a threadgroup per stream and token).
    fn encode_hc_post(e: &FastEnc, op: &MOp, arena: Id, consts: Id, t: usize) {
        let MOp::HcPostNorm {
            pipe,
            x,
            y,
            inj,
            out,
            w,
            p,
            hp,
            hc,
            threads,
            ts,
        } = op
        else {
            unreachable!("not a hyper-connection write")
        };
        e.pipe(*pipe);
        e.buf(arena, *x, 0);
        e.buf(arena, *out, 1);
        e.buf(consts, *w, 2);
        e.bytes(p, 3);
        e.buf(arena, *y, 4);
        e.buf(arena, *inj, 5);
        e.bytes(hp, 6);
        e.bytes(ts, 7);
        e.dispatch((*hc, t), *threads);
    }

    /// Encodes one op of a multi-token plan for `t` tokens at positions `pos..`.
    #[allow(clippy::too_many_arguments)]
    fn encode_multi(&self, e: &FastEnc, op: &MOp, arena: Id, consts: Id, kvb: &[KvB], stb: &[(Id, usize)], pos: usize, t: usize) {
        match op {
            MOp::Barrier => e.barrier(),
            MOp::BarrierFrom(n) => {
                if t >= *n {
                    e.barrier()
                }
            }
            MOp::HcPostNorm { .. } => Self::encode_hc_post(e, op, arena, consts, t),
            MOp::Mamba2 {
                xbc,
                z,
                dt,
                out,
                state,
                cst,
                p,
                t: tk,
                ssd,
                ..
            } => {
                let (pipe, mut ts) = tk.expect("multi-token mamba2");
                ts[0] = t as u32;
                if let Some((chunk, scan, off)) = *ssd {
                    // Each chunk's own terms in parallel, then the chunks in order per block of
                    // state rows.
                    e.pipe(chunk);
                    e.buf(arena, *xbc, 0);
                    e.buf(arena, *dt, 1);
                    e.buf(arena, *out, 2);
                    e.buf(arena, off, 3);
                    e.buf(consts, *cst, 4);
                    e.bytes(p, 5);
                    e.bytes(&ts, 6);
                    e.dispatch((t.div_ceil(SSD_L), p.nh as usize), 128);
                    e.barrier();
                    e.pipe(scan);
                    e.buf(arena, *xbc, 0);
                    e.buf(arena, *z, 1);
                    e.buf(arena, *out, 2);
                    e.buf(arena, off, 3);
                    e.buf(consts, *cst, 4);
                    e.bytes(p, 5);
                    e.bytes(&ts, 6);
                    e.buf(stb[*state].0, stb[*state].1, 7);
                    e.buf(arena, *dt, 8);
                    e.dispatch((p.nh as usize, p.hd as usize / SSD_RB), 128);
                    return;
                }
                e.pipe(pipe);
                e.buf(arena, *xbc, 0);
                e.buf(arena, *z, 1);
                e.buf(arena, *dt, 2);
                e.buf(arena, *out, 3);
                e.buf(stb[*state].0, stb[*state].1, 4);
                e.buf(consts, *cst, 5);
                e.bytes(p, 6);
                e.bytes(&ts, 7);
                // A SIMD-group per state row, 8 rows a threadgroup.
                {
                    // (A SIMD-group a row of the state: any count of them a threadgroup.)
                    let th = e.fit(256, 32);
                    e.dispatch((p.nh as usize, (p.hd as usize).div_ceil(th / 32)), th);
                }
            }
            MOp::Norm {
                pipe,
                x,
                out,
                w,
                p,
                rows,
                threads,
                t: tk,
                rt,
            } => {
                let (sx, so, native) = tk.expect("multi-token norm");
                e.pipe(rt.unwrap_or(*pipe));
                e.buf(consts, w.unwrap_or(0), 2);
                e.bytes(p, 3);
                if rt.is_some() {
                    e.buf(arena, *x, 0);
                    e.buf(arena, *out, 1);
                    e.bytes(&[sx as u32, so as u32], 4);
                    e.dispatch((*rows, t), e.fit(*threads, 32));
                } else if native {
                    e.buf(arena, *x, 0);
                    e.buf(arena, *out, 1);
                    e.dispatch((t, 1), e.fit(*threads, 32));
                } else {
                    for j in 0..t {
                        e.buf(arena, *x + j * sx * 4, 0);
                        e.buf(arena, *out + j * so * 4, 1);
                        e.dispatch((*rows, 1), e.fit(*threads, 32));
                    }
                }
            }
            MOp::Mv {
                pipe,
                nr,
                ks,
                w,
                w2,
                x,
                y,
                mode,
                gate,
                t: None,
                each,
            } => {
                for j in 0..t {
                    let (xo, yo, go) = (*x + j * each.0, *y + j * each.1, *gate + j * each.2);
                    encode_mv(e, *pipe, *nr, *ks, w, w2.as_ref(), (arena, xo), (arena, yo), *mode, (arena, go));
                }
            }
            MOp::Topk {
                pipe,
                logits,
                sel,
                n,
                k,
                scale,
                t: tk,
                slow,
                sigmoid,
                all,
            } => {
                let (sl, ss) = tk.expect("multi-token top-k");
                e.pipe(*pipe);
                e.bytes(&[*n, *k, topk_mode(*sigmoid, scale.is_some(), *all), *slow], 2);
                e.buf(consts, scale.unwrap_or(0), 3);
                for j in 0..t {
                    e.buf(arena, *logits + j * sl, 0);
                    e.buf(arena, *sel + j * ss, 1);
                    e.dispatch((1, 1), e.fit((*n as usize).next_multiple_of(32), 32));
                }
            }
            MOp::Experts {
                pair,
                nr,
                sum,
                tabs,
                fused,
                gelu,
                add,
                g,
                d,
                x,
                sel,
                act,
                y,
                h,
                inter,
                k,
                edit: None,
                t: tk,
                tb,
                lora,
                relu2,
                route,
                side,
                sum_gate,
                ..
            } => {
                // Every token's gate / up pairs (each picking its token's top k with `route`,
                // the shared expert's down rows beside them with `side`), then every token's down
                // projections.
                let [sx, ssel, sact, sy] = tk.expect("multi-token experts");
                if lora.is_some() {
                    return self.encode_xlora(e, op, arena, consts, t, [sx, ssel, sact, sy]);
                }
                let p = |n_out: usize, n_in: usize, mode: MvMode, q: (u32, u32), r2: usize| MvParams {
                    n_out: n_out as u32,
                    n_in: n_in as u32,
                    mode: mode as u32,
                    rows_per_tg: 1,
                    gpr: q.0,
                    gk: q.1,
                    ldy: *k as u32,
                    _p: r2 as u32,
                    ..Default::default()
                };
                e.pipe(*pair);
                e.buf(tabs[0], 0, 0);
                e.buf(if *fused { tabs[0] } else { tabs[1] }, 0, 1);
                let am = if *relu2 {
                    MvMode::Relu2
                } else if *gelu {
                    MvMode::GeluPair
                } else {
                    MvMode::SiluPair
                };
                e.bytes(&p(*inter, *h, am, *g, if *fused { *inter } else { 0 }), 4);
                if let Some((_, n, kk, _)) = route {
                    e.bytes(&[*n, *kk, 0u32, 0u32], 7);
                }
                for j in 0..t {
                    e.buf(arena, *x + j * sx, 2);
                    e.buf(arena, *act + j * sact, 3);
                    e.buf(arena, *sel + j * ssel, 5);
                    if let Some((logits, _, _, sl)) = route {
                        e.buf(arena, *logits + j * sl, 6);
                    }
                    e.dispatch((*inter / nr[0].0, *k), nr[0].1);
                }
                if let Some(side) = side {
                    self.encode_multi(e, side, arena, consts, kvb, stb, pos, t);
                }
                e.barrier();
                e.buf(tabs[2], 0, 0);
                e.buf(tabs[2], 0, 1);
                // SumAddGated's gate as a float offset from the selection (token 0's; the
                // others' `gs - ssel` floats further each, `XB::_p0`).
                let (sum_mode, goff, gstep) = match sum_gate {
                    Some((gv, gs)) => (
                        MvMode::SumAddGated,
                        ((*gv as isize - *sel as isize) / 4) as i32 as u32 as usize,
                        ((*gs as isize - ssel as isize) / 4) as i32,
                    ),
                    None => (if *add { MvMode::Add } else { MvMode::Store }, 0, 0),
                };
                e.bytes(&p(*h, *inter, sum_mode, *d, goff), 4);
                match tb.filter(|_| t > 1) {
                    Some(bsum) => {
                        // Every token's sums in one dispatch (`MVXB` in the shader).
                        let xb = [
                            t as u32,
                            (sx / 4) as u32,
                            (ssel / 4) as u32,
                            (sact / 4) as u32,
                            (sy / 4) as u32,
                            gstep as u32,
                            0,
                            0,
                        ];
                        e.pipe(bsum);
                        e.buf(arena, *act, 2);
                        e.buf(arena, *y, 3);
                        e.buf(arena, *sel, 5);
                        e.bytes(&xb, 6);
                        e.dispatch((t, *h / nr[1].0), nr[1].1);
                    }
                    None => {
                        e.pipe(*sum);
                        for j in 0..t {
                            if j > 0 && sum_gate.is_some() {
                                let o = (goff as u32 as i32 + j as i32 * gstep) as u32 as usize;
                                e.bytes(&p(*h, *inter, sum_mode, *d, o), 4);
                            }
                            e.buf(arena, *act + j * sact, 2);
                            e.buf(arena, *y + j * sy, 3);
                            e.buf(arena, *sel + j * ssel, 5);
                            e.dispatch((*h / nr[1].0, 1), nr[1].1);
                        }
                    }
                }
            }
            MOp::Mv {
                w,
                w2,
                x,
                y,
                mode,
                gate,
                t: Some(tk),
                ..
            } => {
                let (pipes, sx, sy, sgate) = tk;
                encode_mvk_plan(
                    e,
                    pipes,
                    w,
                    w2.as_ref(),
                    *mode,
                    t,
                    (arena, *x),
                    (arena, *y),
                    (arena, *gate),
                    (*sx as usize, *sy as usize, *sgate as usize),
                );
            }
            MOp::QkRope {
                qkv,
                qo,
                kv,
                qn,
                kn,
                p,
                t: tk,
                half,
                ..
            } => {
                let (pipe, sq, so, cs) = tk.expect("multi-token rope");
                let mut p = *p;
                p.pos = (pos - self.kv_shift(*kv, &kvb[*kv], pos)) as u32;
                p._p[1] = kvb[*kv].2;
                let half = half.filter(|h| pos + t <= h.2);
                p._p[0] = half.is_some() as u32;
                e.pipe(pipe);
                e.buf(arena, *qkv, 0);
                e.buf(arena, *qo, 1);
                e.buf(kvb[*kv].0, 0, 2);
                e.buf(kvb[*kv].1, 0, 3);
                e.buf(consts, qn.unwrap_or(0), 4);
                e.buf(consts, kn.unwrap_or(0), 5);
                e.bytes(&p, 6);
                e.buf(arena, cs, 7);
                e.bytes(&[sq, so, 2 * p.half_rot, 0u32], 8);
                // (Bound also when no half rows are written, `_p[0]` 0: the kernel declares
                // both, and Metal's validation layer refuses a dispatch with a declared
                // buffer missing. The arena then, which the kernel does not touch through
                // them.)
                let (kh, vh) = half.map_or((0, 0), |h| (h.0, h.1));
                e.buf(arena, kh, 9);
                e.buf(arena, vh, 10);
                e.dispatch(((p.nh + 2 * p.nkv) as usize, t), p.hd as usize);
            }
            MOp::AddNorm {
                y,
                x,
                out,
                wy,
                wn,
                p,
                threads,
                t: tk,
                ..
            } => {
                let (pipe, ts) = tk.expect("multi-token add-norm");
                e.pipe(pipe);
                e.buf(arena, *y, 0);
                e.buf(arena, *x, 1);
                e.buf(arena, *out, 2);
                e.buf(consts, *wy, 3);
                e.buf(consts, *wn, 4);
                e.bytes(p, 5);
                e.bytes(&ts, 6);
                e.dispatch((1, t), e.fit(*threads, 32));
            }
            MOp::Ew {
                a, b, out, n, p, t: tk, ..
            } => {
                let (pipe, ts) = tk.expect("multi-token elementwise");
                e.pipe(pipe);
                e.buf(arena, *a, 0);
                e.buf(arena, *b, 1);
                e.buf(arena, *out, 2);
                e.bytes(p, 3);
                e.bytes(n, 4);
                e.bytes(&ts, 5);
                e.dispatch_flat(*n as usize, t, 256);
            }
            MOp::LoraDown { .. } | MOp::LoraUp { .. } => self.encode_lora(e, op, arena, consts, t),
            MOp::Fold { pipe, x, out, signs, p } => {
                e.pipe(*pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, *out, 1);
                e.buf(consts, *signs, 2);
                e.bytes(p, 3);
                e.dispatch(((p.n / p.block) as usize, t), e.fit(p.block.min(1024) as usize, 32));
            }
            MOp::Glu {
                g, u, out, n, gelu, t: tk, ..
            } => {
                let (pipe, ts) = tk.expect("multi-token glu");
                e.pipe(pipe);
                e.buf(arena, *g, 0);
                e.buf(arena, *u, 1);
                e.buf(arena, *out, 2);
                e.bytes(&[*n, *gelu], 3);
                e.bytes(&ts, 4);
                e.dispatch_flat(*n as usize, t, 256);
            }
            MOp::GdnConv {
                x,
                out,
                state,
                w,
                dim,
                kc,
                t: tk,
                bias,
                ..
            } => {
                let (pipe, sx, so) = tk.expect("multi-token conv");
                e.pipe(pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, *out, 1);
                e.buf(stb[*state].0, stb[*state].1, 2);
                e.buf(consts, *w, 3);
                e.bytes(&[*dim, *kc], 4);
                e.bytes(&[t as u32, sx, so, bias.is_some() as u32], 5);
                e.buf(consts, bias.unwrap_or(0), 6);
                e.dispatch_flat(*dim as usize, 1, 256);
            }
            MOp::GdnRule {
                c,
                z,
                b,
                a,
                out,
                state,
                cst,
                p,
                threads,
                t: tk,
                ..
            } => {
                let (pipe, sc, sp, so) = tk.expect("multi-token delta rule");
                e.pipe(pipe);
                e.buf(arena, *c, 0);
                e.buf(arena, *z, 1);
                e.buf(arena, *b, 2);
                e.buf(arena, *a, 3);
                e.buf(arena, *out, 4);
                e.buf(stb[*state].0, stb[*state].1, 5);
                e.buf(consts, *cst, 6);
                e.bytes(p, 7);
                e.bytes(&[t as u32, sc, sp, so], 8);
                e.dispatch((p.nv as usize, 1), *threads as usize);
            }
            MOp::Attn {
                grp,
                pipe,
                narrow,
                combine,
                q,
                out,
                kv,
                gate,
                window,
                p,
                threads,
                hd,
                t: tk,
                block,
                sel,
                v,
                ..
            } => {
                let (sq, so, sg) = tk.expect("multi-token attention");
                let shift = self.kv_shift(*kv, &kvb[*kv], pos);
                for j in 0..t {
                    let list = qsa_list(sel, pos + j);
                    // Token j attends to the positions up to its own, split as a single-token
                    // step at that position would be; a draft block's tokens to the context
                    // before the block and to the block.
                    let (len, lo) = match block {
                        None => {
                            let len = pos + j + 1;
                            (len, window.map_or(0, |w| len.saturating_sub(w)))
                        }
                        // (`own`: DFlash-2's rows, the window before their own positions.)
                        Some((causal, w, own)) => (
                            if *causal { pos + j + 1 } else { pos + t },
                            match (*w, *own) {
                                (0, _) => 0,
                                (w, false) => pos.saturating_sub(w),
                                (w, true) => (pos + j + 1).saturating_sub(w),
                            },
                        ),
                    };
                    let mut p = *p;
                    p.len = (len - shift) as u32;
                    p.lo = (lo - shift) as u32;
                    let mut pipe = *pipe;
                    if let (Some(sl), Some(s)) = (list, sel) {
                        (pipe, p.len, p.lo) = (sl.0, sl.2 as u32, 0);
                        e.buf(arena, sl.1 + j * s.4, 7);
                    }
                    let n = (p.len - p.lo) as usize;
                    let chunk = n.div_ceil(ATTN_MAX_SPLIT).next_multiple_of(256).max(256);
                    p.nsplit = n.div_ceil(chunk) as u32;
                    p.chunk = chunk as u32;
                    let part = self.part + j * self.part_stride;
                    let gt = gate.map_or(0, |g| g + j * sg);
                    let av = v.as_deref().and_then(|v| v.choose(*grp, n, false, p.nh as usize));
                    let mut grp = *grp;
                    if sel.is_none() {
                        (pipe, grp) = attn_narrow(pipe, grp, narrow, n);
                    }
                    if let Some((vp, vg, chunk, ns)) = av {
                        (pipe, grp) = (vp, vg);
                        p.chunk = chunk as u32;
                        p.nsplit = ns as u32;
                        e.buf(arena, part + self.part_stride - ATTV_CNT * 4, 7);
                    }
                    e.pipe(pipe);
                    e.buf(arena, *q + j * sq, 0);
                    e.buf(kvb[*kv].0, 0, 1);
                    e.buf(kvb[*kv].1, 0, 2);
                    e.buf(arena, *out + j * so, 3);
                    e.buf(arena, gt, 4);
                    e.bytes(&p, 5);
                    e.buf(arena, part, 6);
                    e.dispatch((p.nh as usize / grp, p.nsplit as usize), *threads);
                    if p.nsplit > 1 && av.is_none() {
                        e.barrier();
                        e.pipe(*combine);
                        e.buf(arena, part, 0);
                        e.buf(arena, *out + j * so, 1);
                        e.buf(arena, gt, 2);
                        e.bytes(&p, 3);
                        e.bytes(hd, 4);
                        e.dispatch((p.nh as usize, 1), e.fit(256, 32));
                    }
                }
            }
            MOp::PleGate {
                k,
                q,
                v,
                out,
                n,
                hc,
                t: tk,
                ..
            } => {
                let (pipe, ts) = tk.expect("multi-token n-gram gate");
                e.pipe(pipe);
                e.buf(arena, *k, 0);
                e.buf(arena, *q, 1);
                e.buf(arena, *v, 2);
                e.buf(arena, *out, 3);
                e.bytes(&[*n, *hc], 4);
                e.bytes(&ts, 5);
                e.dispatch((*hc as usize, t), e.fit(1024, 32));
            }
            MOp::BlockConv {
                pipe,
                x,
                k,
                base,
                out,
                p,
                ts,
            } => {
                e.pipe(*pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, *k, 1);
                e.buf(consts, *base, 2);
                e.buf(arena, *out, 3);
                e.bytes(p, 4);
                e.bytes(ts, 5);
                e.dispatch(((p[0] as usize).div_ceil(256), t), e.fit(256, 32));
            }
            MOp::LoopBlend {
                a,
                u,
                v,
                out,
                coef,
                hc,
                p,
                t: tk,
                ..
            } => {
                let (pipe, ts) = tk.expect("multi-token loop blend");
                e.pipe(pipe);
                e.buf(arena, *a, 0);
                e.buf(arena, *u, 1);
                e.buf(arena, *v, 2);
                e.buf(arena, *out, 3);
                e.buf(consts, *coef, 4);
                e.bytes(p, 5);
                e.bytes(&ts, 6);
                e.dispatch((*hc as usize, t), e.fit(1024, 32));
            }
            MOp::QsaKey {
                pipe, k, kv, w, p, t: tk, ..
            } => {
                let mut p = *p;
                p.pos = pos as u32;
                p.t = t as u32;
                e.pipe(*pipe);
                e.buf(arena, *k, 0);
                e.buf(kvb[*kv].0, 0, 1);
                e.buf(kvb[*kv].1, 0, 2);
                e.buf(consts, *w, 3);
                e.bytes(&p, 4);
                e.buf(arena, tk.expect("multi-token indexer keys"), 5);
                e.dispatch((1, 1), p.d as usize);
            }
            MOp::QsaScore {
                pipe,
                lanes,
                q,
                kv,
                w,
                p,
                top,
                scores,
                t: tk,
                sel,
                ..
            } => {
                let (sq, region, cs) = tk.expect("multi-token indexer scores");
                let (topk, sel, sl) = sel.expect("multi-token indexer selection");
                let r = p.r as usize;
                // Tokens past the budget, their rows as long as the last one's, as many rows at a
                // time as the region holds.
                let j0 = ((*top + 1) * r).saturating_sub(pos + 1).min(t);
                let ss = ((pos + t) / r).next_multiple_of(64) * 4;
                // (No block yet in a pass that ends before the first one is whole: no rows, and
                // every token is under the budget.)
                let group = region.checked_div(ss).unwrap_or(1).max(1);
                let mut g0 = j0;
                while g0 < t {
                    let g1 = (g0 + group).min(t);
                    if g0 > j0 {
                        e.barrier();
                    }
                    // One row of threadgroups per token. Each row sees
                    // only the complete blocks at that token's position.
                    // The kernels use the final row's padded length as
                    // their stride, bounded by ss for the whole pass.
                    let mut p = *p;
                    p.pos = (pos + g0) as u32;
                    p.q_stride = (sq / 4) as u32;
                    e.pipe(*pipe);
                    e.buf(arena, *q + g0 * sq, 0);
                    e.buf(kvb[*kv].1, 0, 1);
                    e.buf(consts, *w, 2);
                    e.buf(arena, *scores, 3);
                    e.bytes(&p, 4);
                    e.buf(arena, cs + g0 * 2 * p.half_rot as usize * 4, 5);
                    e.dispatch_flat((pos + g1) / r * lanes, g1 - g0, 256);
                    e.barrier();
                    e.pipe(topk);
                    e.buf(arena, *scores, 0);
                    e.buf(arena, sel + g0 * sl, 1);
                    e.bytes(&[(sl / 4) as u32, *top as u32, r as u32, p.pos], 2);
                    e.dispatch((1, g1 - g0), e.fit(1024, 32));
                    g0 = g1;
                }
            }
            MOp::QsaTopk { .. } => unreachable!("multi-token plans select in QsaScore"),
            MOp::Experts { .. } | MOp::Steer { .. } | MOp::NeuronEdit { .. } => {
                unreachable!("single-token op in a multi-token plan")
            }
            MOp::XHalf { .. }
            | MOp::Gemm { .. }
            | MOp::GemmF32 { .. }
            | MOp::AddRows { .. }
            | MOp::PfTopk { .. }
            | MOp::PfExperts(..)
            | MOp::PfGdn { .. }
            | MOp::PfAttn { .. }
            | MOp::PfFlash { .. }
            | MOp::PfKvHalf { .. }
            | MOp::NormHalf { .. }
            | MOp::AddNormHalf { .. }
            | MOp::PfMoeTail { .. }
            | MOp::GluHalf { .. } => unreachable!("prefill op in a multi-token plan"),
        }
    }
}

/// `pfx_lora_*` parameters (see the shader's `PxLoraP`).
#[repr(C)]
struct PxLoraParams {
    n_in: u32,
    r: u32,
    n: u32,
    xs: u32,
    split: u32,
    gelu: u32,
    _p: [u32; 2],
}

/// `xlora_*` parameters (see the shader's `XLoraP`).
#[repr(C)]
struct XLoraParams {
    n_in: u32,
    r: u32,
    n_out: u32,
    xs: u32,
    k: u32,
    gelu: u32,
    _p: [u32; 2],
}

impl MetalPlan<'_> {
    /// Encodes `MOp::LoraDown` / `MOp::LoraUp` for `t` tokens.
    fn encode_lora(&self, e: &FastEnc, op: &MOp, arena: Id, consts: Id, t: usize) {
        match op {
            MOp::LoraDown { pipe, a, x, u, p } => {
                e.pipe(*pipe);
                e.buf(consts, *a, 0);
                e.buf(arena, *x, 1);
                e.buf(arena, *u, 2);
                e.bytes(p, 3);
                e.dispatch(((p.n_out * p.r) as usize, t), 256);
            }
            MOp::LoraUp {
                pipe,
                bt,
                sc,
                u,
                y,
                gate,
                p,
            } => {
                e.pipe(*pipe);
                e.buf(consts, *bt, 0);
                e.buf(consts, *sc, 1);
                e.buf(arena, self.strengths.0, 2);
                e.buf(arena, *u, 3);
                e.buf(arena, *y, 4);
                e.buf(arena, gate.unwrap_or(*y), 5);
                e.bytes(p, 6);
                e.dispatch(((p.n_out as usize).div_ceil(256), t), 256);
            }
            _ => {}
        }
    }

    /// Encodes an `MOp::Experts` with LoRA updates for `t` tokens (`ts`: the x, selection,
    /// activation and y strides in bytes; 0 for one token), each stage over every token: the
    /// pairs (raw outputs with a gate / up update), the updates and the activation, the neuron
    /// edits, the down projections, then their updates.
    fn encode_xlora(&self, e: &FastEnc, op: &MOp, arena: Id, consts: Id, t: usize, ts: [usize; 4]) {
        let MOp::Experts {
            pair,
            nr,
            sum,
            tabs,
            fused,
            gelu,
            add,
            g,
            d,
            x,
            sel,
            act,
            y,
            h,
            inter,
            k,
            edit,
            lora: Some(l),
            ..
        } = op
        else {
            return;
        };
        let [sx, ssel, sact, sy] = ts;
        let [sraw, su] = if t > 1 { l.t } else { [0, 0] };
        let (h, mi, k) = (*h, *inter, *k);
        let p = |n_out: usize, n_in: usize, mode: MvMode, q: (u32, u32), r2: usize| MvParams {
            n_out: n_out as u32,
            n_in: n_in as u32,
            mode: mode as u32,
            rows_per_tg: 1,
            gpr: q.0,
            gk: q.1,
            ldy: k as u32,
            _p: r2 as u32,
            ..Default::default()
        };
        let xp = |n_in: usize, r: u32, n_out: usize, xs: usize| XLoraParams {
            n_in: n_in as u32,
            r,
            n_out: n_out as u32,
            xs: xs as u32,
            k: k as u32,
            gelu: *gelu as u32,
            _p: [0; 2],
        };
        e.pipe(*pair);
        e.buf(tabs[0], 0, 0);
        e.buf(if *fused { tabs[0] } else { tabs[1] }, 0, 1);
        let am = match (&l.gate_up, *gelu) {
            (Some(_), _) => MvMode::RawPair,
            (None, true) => MvMode::GeluPair,
            (None, false) => MvMode::SiluPair,
        };
        e.bytes(&p(mi, h, am, *g, if *fused { mi } else { 0 }), 4);
        let out = if l.gate_up.is_some() { (l.raw, sraw) } else { (*act, sact) };
        for j in 0..t {
            e.buf(arena, *x + j * sx, 2);
            e.buf(arena, out.0 + j * out.1, 3);
            e.buf(arena, *sel + j * ssel, 5);
            e.dispatch((mi / nr[0].0, k), nr[0].1);
        }
        e.barrier();
        if let Some(gu) = &l.gate_up {
            e.pipe(l.down);
            e.buf(consts, gu.a, 0);
            e.bytes(&xp(h, gu.r, 2 * mi, 0), 4);
            for j in 0..t {
                e.buf(arena, *x + j * sx, 1);
                e.buf(arena, l.u + j * su, 2);
                e.buf(arena, *sel + j * ssel, 3);
                e.dispatch((gu.r as usize, k), 128);
            }
            e.barrier();
            e.pipe(l.act);
            e.buf(consts, gu.bt, 2);
            e.buf(consts, gu.sc, 3);
            e.buf(arena, self.strengths.0, 4);
            e.bytes(&xp(h, gu.r, mi, 0), 7);
            for j in 0..t {
                e.buf(arena, l.raw + j * sraw, 0);
                e.buf(arena, l.u + j * su, 1);
                e.buf(arena, *sel + j * ssel, 5);
                e.buf(arena, *act + j * sact, 6);
                e.dispatch_flat(mi, k, 256);
            }
            e.barrier();
        }
        if let Some((pipe, hot, n)) = edit {
            e.pipe(*pipe);
            e.buf(arena, *act, 0);
            e.buf(arena, *hot, 1);
            e.buf(arena, *sel, 2);
            e.bytes(&[*n, mi as u32, k as u32, 1u32], 3);
            e.dispatch(((*n as usize).div_ceil(64), 1), 64);
            e.barrier();
        }
        e.pipe(*sum);
        e.buf(tabs[2], 0, 0);
        e.buf(tabs[2], 0, 1);
        e.bytes(&p(h, mi, if *add { MvMode::Add } else { MvMode::Store }, *d, 0), 4);
        for j in 0..t {
            e.buf(arena, *act + j * sact, 2);
            e.buf(arena, *y + j * sy, 3);
            e.buf(arena, *sel + j * ssel, 5);
            e.dispatch((h / nr[1].0, 1), nr[1].1);
        }
        if let Some(dn) = &l.dn {
            e.barrier();
            e.pipe(l.down);
            e.buf(consts, dn.a, 0);
            e.bytes(&xp(mi, dn.r, h, mi), 4);
            for j in 0..t {
                e.buf(arena, *act + j * sact, 1);
                e.buf(arena, l.u + j * su, 2);
                e.buf(arena, *sel + j * ssel, 3);
                e.dispatch((dn.r as usize, k), 128);
            }
            e.barrier();
            e.pipe(l.up);
            e.buf(consts, dn.bt, 1);
            e.buf(consts, dn.sc, 2);
            e.buf(arena, self.strengths.0, 3);
            e.bytes(&xp(mi, dn.r, h, mi), 6);
            for j in 0..t {
                e.buf(arena, l.u + j * su, 0);
                e.buf(arena, *sel + j * ssel, 4);
                e.buf(arena, *y + j * sy, 5);
                e.dispatch_flat(h, 1, 256);
            }
        }
    }
}

impl MetalPlan<'_> {
    /// Prefill plans: the routing of `t` tokens for `x`'s layer, read back from the arena, as
    /// grouped GEMM work in the staging buffer (as `Backend::moe`): each expert's rows gathered
    /// one segment after another, padded to whole tiles (`super::GroupedRows`). Returns the rows
    /// and the tiles of each size.
    fn pf_route(&self, pf: &PfState, x: &PfExperts, t: usize) -> Option<(usize, [usize; 3])> {
        let base = self.f.contents(self.arena);
        let k = x.k;
        // The preceding routing command has finished. Read both ids
        // and weight bits in place, skipping any padding between rows.
        let selection = |j: usize| {
            // SAFETY: the arena has t selection rows of k ids then k
            // weights. The destination staging buffer is separate.
            unsafe { std::slice::from_raw_parts((base.add(x.sel) as *const u32).add(j * x.sel_stride), 2 * k) }
        };
        let mut count = vec![0usize; x.n_exp];
        for j in 0..t {
            for &e in &selection(j)[..k] {
                *count.get_mut(e as usize)? += 1;
            }
        }
        if let Some(p) = std::env::var_os("OXINFER_PF_ROUTES") {
            // Rows per expert of each layer (u32 tokens, then n_exp counts) for moe_bench.
            use std::io::Write;
            let rec: Vec<u8> = std::iter::once(t)
                .chain(count.iter().copied())
                .flat_map(|v| (v as u32).to_le_bytes())
                .collect();
            let _ = std::fs::OpenOptions::new()
                .append(true)
                .create(true)
                .open(p)
                .and_then(|mut f| f.write_all(&rec));
        }
        let layout = super::GroupedRows::new(count);
        let (ntiles, rows, tiles) = (layout.ntiles, layout.rows, layout.tile_count());
        if rows > pf.max_rows || tiles > pf.max_tiles {
            return None;
        }
        let sb = self.f.contents(pf.stage);
        // SAFETY: the staging regions were sized for max_rows rows and max_tiles tiles.
        unsafe {
            let src = std::slice::from_raw_parts_mut(sb.add(pf.st[0]) as *mut u32, rows);
            src.fill(u32::MAX);
            let rexp = std::slice::from_raw_parts_mut(sb.add(pf.st[9]) as *mut u32, rows);
            rexp.fill(u32::MAX);
            let slots = std::slice::from_raw_parts_mut(sb.add(pf.st[2]) as *mut [u32; 2], t * k);
            let mut start = layout.stage(std::slice::from_raw_parts_mut(sb.add(pf.st[1]).cast(), tiles));
            for j in 0..t {
                let row = selection(j);
                for i in 0..k {
                    let e = row[i] as usize;
                    let r = start[e];
                    start[e] += 1;
                    src[r] = j as u32;
                    rexp[r] = e as u32;
                    slots[j * k + i] = [r as u32, row[k + i]];
                }
            }
        }
        Some((rows, ntiles))
    }

    /// Encodes one op of a prefill plan for `t` tokens at `pos` (`run`: the routing of the MoE
    /// layer, see [`Self::pf_route`]).
    #[allow(clippy::too_many_arguments)]
    fn encode_pf(
        &self,
        e: &FastEnc,
        op: &MOp,
        arena: Id,
        consts: Id,
        kvb: &[KvB],
        stb: &[(Id, usize)],
        pos: usize,
        t: usize,
        run: &std::cell::Cell<(usize, [usize; 3])>,
    ) {
        let pf = self.pf.as_ref().unwrap();
        let m = self.be.mma.as_ref().unwrap();
        // GEMM row tiles: 32 rows for short chunks, else 128.
        let (tile, tm) = if t <= super::MMA_SMALL {
            (1, super::MMA_TM_S)
        } else {
            (0, super::MMA_TM)
        };
        let rows = t.next_multiple_of(tm);
        #[repr(C)]
        struct Xh {
            n: u32,
            gather: u32,
            stride: u32,
            _p: u32,
        }
        match op {
            MOp::AddNormHalf {
                pipe,
                y,
                x,
                out,
                wy,
                wn,
                p,
                ts,
                ex,
                ex_out,
                ex_w,
            } => {
                e.pipe(*pipe);
                e.buf(arena, *y, 0);
                e.buf(arena, *x, 1);
                e.buf(arena, *out, 2);
                e.buf(consts, *wy, 3);
                e.buf(consts, *wn, 4);
                e.bytes(p, 5);
                e.bytes(ts, 6);
                e.buf(arena, pf.xh, 7);
                e.buf(arena, pf.rs, 8);
                e.bytes(ex, 9);
                e.buf(arena, ex_out[0], 10);
                e.buf(consts, ex_w[0], 11);
                e.buf(arena, ex_out[1], 12);
                e.buf(consts, ex_w[1], 13);
                e.dispatch((rows, 1), 256);
            }
            MOp::PfMoeTail {
                pipe,
                ex,
                wd,
                we,
                y,
                x,
                out,
                wy,
                wn,
                p,
                ts,
            } => {
                e.pipe(*pipe);
                e.buf(arena, *y, 0);
                e.buf(arena, *x, 1);
                e.buf(arena, *out, 2);
                e.buf(consts, *wy, 3);
                e.buf(consts, *wn, 4);
                e.bytes(p, 5);
                e.bytes(ts, 6);
                e.buf(arena, pf.xh, 7);
                e.buf(arena, pf.rs, 8);
                e.buf(pf.stage, pf.st[8], 9);
                e.buf(pf.stage, pf.st[2], 10);
                e.buf(consts, *wd, 11);
                e.buf(consts, *we, 12);
                e.bytes(&(pf.experts[*ex].k as u32), 13);
                e.dispatch((rows, 1), 256);
            }
            MOp::NormHalf { pipe, x, out, w, p } => {
                e.pipe(*pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, *out, 1);
                e.buf(consts, w.unwrap_or(0), 2);
                e.bytes(p, 3);
                e.buf(arena, pf.xh, 4);
                e.buf(arena, pf.rs, 5);
                e.dispatch((rows, 1), 256);
            }
            MOp::GluHalf {
                pipe,
                g,
                u,
                out,
                n,
                gelu,
                ts,
            } => {
                e.pipe(*pipe);
                e.buf(arena, *g, 0);
                e.buf(arena, *u, 1);
                e.buf(arena, *out, 2);
                e.bytes(&[*n, *gelu], 3);
                e.bytes(ts, 4);
                e.buf(arena, pf.xh, 5);
                e.buf(arena, pf.rs, 6);
                e.dispatch((rows, 1), 256);
            }
            MOp::XHalf { pipe, x, stride, n } => {
                e.pipe(*pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, pf.xh, 1);
                e.buf(arena, pf.rs, 2);
                e.bytes(
                    &Xh {
                        n: *n,
                        gather: 0,
                        stride: *stride,
                        _p: 0,
                    },
                    3,
                );
                e.buf(arena, 0, 4);
                e.dispatch((rows, 1), 256);
            }
            MOp::Gemm {
                pipes,
                narrow,
                data,
                scales,
                w_off,
                s_off,
                offs,
                n_out,
                n_in,
                y,
                ldy,
                add,
                pair,
                split,
            } => {
                // Narrow outputs without matrix units: the K range in parts, then their sum.
                if let Some((pipe, sum, at)) = split
                    && offs.is_none()
                    && pair.is_none()
                    && let (s @ 2.., kc) = pf_split(*n_out, *n_in, t)
                {
                    let rk = t.next_multiple_of(super::MMA_TM_S);
                    let stride = (rk * n_out) as u32;
                    e.pipe(*pipe);
                    e.buf(*data, 0, 0);
                    e.buf(*scales, 0, 1);
                    e.buf(arena, pf.xh, 2);
                    e.buf(arena, *at, 3);
                    e.bytes(
                        &super::MmaParams {
                            n_out: *n_out as u32,
                            n_in: *n_in as u32,
                            w_off: *w_off,
                            s_off: *s_off,
                            rows: rk as u32,
                            _p: [0; 3],
                        },
                        4,
                    );
                    e.buf(arena, pf.rs, 5);
                    e.bytes(&[kc as u32, stride], 9);
                    e.dispatch3((n_out / 64, rk / super::MMA_TM_S, s), 128);
                    e.barrier();
                    e.pipe(*sum);
                    e.buf(arena, *at, 0);
                    e.buf(arena, *y, 1);
                    e.bytes(
                        &[*n_out as u32, if *ldy != 0 { *ldy } else { *n_out as u32 }, s as u32, *add as u32],
                        2,
                    );
                    e.bytes(&stride, 3);
                    e.dispatch((n_out.div_ceil(256), t), 256);
                    return;
                }
                // Few 128-row tiles (narrow outputs): 64-row ones, or 32-row ones if those are
                // still few, keep more of the GPU busy. Without matrix units always 64-row ones
                // (the SIMD-group kernels run 128-row tiles as two of 64, ~10% slower).
                let few = |tm: usize| (n_out / pipes[0].1) * t.next_multiple_of(tm) / tm < PF_SMALL_TILES;
                let (tile, tm) = match tile {
                    0 if !few(tm) && m.units => (0, tm),
                    0 if !few(PF_TM_M) => (2, PF_TM_M),
                    _ => (1, super::MMA_TM_S),
                };
                // Whole tiles, and a short remainder in 32-row tiles rather than one mostly
                // padded tile (513 tokens: 544 rows instead of 640); disjoint rows, one pass.
                let full = if tile != 1 && !t.is_multiple_of(tm) && t % tm <= PF_REM_ROWS {
                    t / tm * tm
                } else {
                    t.next_multiple_of(tm)
                };
                let grids = [(tile, 0, full / tm), (1, full, (t - t.min(full)).div_ceil(super::MMA_TM_S))];
                for (tile, start, n) in grids {
                    if n == 0 {
                        continue;
                    }
                    // The allocation and grid stay padded. SIMD-group
                    // stores only need all eight rows of the last block.
                    let written = if !m.units && tile == 1 { t.next_multiple_of(8) } else { rows };
                    let (pipe, tn) = pipes[tile];
                    let (pipe, tn, threads) = narrow.and_then(|p| p.pick(tile == 1, t - start)).unwrap_or((pipe, tn, 128));
                    e.pipe(pipe);
                    e.buf(*data, 0, 0);
                    e.buf(*scales, 0, 1);
                    e.buf(arena, pf.xh, 2);
                    e.buf(arena, *y, 3);
                    e.bytes(
                        &super::MmaParams {
                            n_out: *n_out as u32,
                            n_in: *n_in as u32,
                            w_off: *w_off,
                            s_off: *s_off,
                            rows: written as u32,
                            _p: [*ldy, start as u32, *add as u32],
                        },
                        4,
                    );
                    e.buf(arena, pf.rs, 5);
                    if let Some((ob, op)) = offs {
                        e.buf(*ob, 0, 6);
                        e.bytes(op, 7);
                    }
                    if let Some((d2, s2, pq)) = pair {
                        e.buf(*d2, 0, 6);
                        e.buf(*s2, 0, 7);
                        e.bytes(pq, 8);
                    }
                    e.dispatch((n_out / tn, n), threads);
                }
            }
            MOp::GemmF32 {
                pipe,
                w,
                x,
                y,
                n_out,
                n_in,
            } => {
                e.pipe(*pipe);
                e.buf(consts, 0, 0);
                e.buf(consts, 0, 1);
                e.buf(arena, *x, 2);
                e.buf(arena, *y, 3);
                e.bytes(&[*n_out as u32, *n_in as u32, (*w / 4) as u32, 0], 4);
                e.dispatch((n_out / 32, t.div_ceil(32)), 128);
            }
            MOp::AddRows { pipe, y, x, gate, n, ts } => {
                e.pipe(*pipe);
                e.buf(arena, *y, 0);
                e.buf(arena, *x, 1);
                e.buf(arena, *gate, 2);
                e.bytes(n, 3);
                e.bytes(ts, 4);
                e.dispatch_flat(*n as usize, t, 256);
            }
            MOp::PfTopk {
                pipe,
                logits,
                sel,
                n,
                k,
                scale,
                ts,
                sigmoid,
                all,
            } => {
                e.pipe(*pipe);
                e.buf(arena, *logits, 0);
                e.buf(arena, *sel, 1);
                e.bytes(&[*n, *k, topk_mode(*sigmoid, scale.is_some(), *all), 0], 2);
                e.buf(consts, scale.unwrap_or(0), 3);
                e.bytes(ts, 4);
                e.dispatch((t, 1), e.fit((*n as usize).next_multiple_of(32), 32));
            }
            MOp::PfExperts(i, phase) => {
                let x = &pf.experts[*i];
                // One phase, or all of them with barriers between.
                let all = *phase == PF_X_ALL;
                let on = |k: u8| all || *phase == k;
                let bar = || {
                    if all {
                        e.barrier();
                    }
                };
                let (er, nt) = run.get();
                let (h, mi) = (x.h, x.inter);
                let st = |j: usize| pf.st[j];
                let sb = pf.stage;
                // Routed on the device: the grids' sizes come from `pf_route`'s output.
                let dev = pf.route.is_some();
                if let Some(route) = pf.route.filter(|_| on(0)) {
                    #[repr(C)]
                    struct Rt {
                        t: u32,
                        k: u32,
                        n_exp: u32,
                        sel_stride: u32,
                        max_tiles: u32,
                        gu_x: u32,
                        dn_x: u32,
                        _p: u32,
                    }
                    e.pipe(route);
                    e.buf(arena, x.sel, 0);
                    e.buf(sb, st(0), 1);
                    e.buf(sb, st(9), 2);
                    e.buf(sb, st(2), 3);
                    e.buf(sb, st(1), 4);
                    e.buf(sb, st(11), 5);
                    e.bytes(
                        &Rt {
                            t: t as u32,
                            k: x.k as u32,
                            n_exp: x.n_exp as u32,
                            sel_stride: x.sel_stride as u32,
                            max_tiles: pf.max_tiles as u32,
                            // (The pair GEMMs: 32 outputs of each of gate and up a threadgroup.)
                            gu_x: (if x.relu2 || (x.up.is_some() && x.pair.is_none()) {
                                mi
                            } else {
                                2 * mi
                            } / 64) as u32,
                            dn_x: (h / 64) as u32,
                            _p: 0,
                        },
                        6,
                    );
                    e.dispatch((x.n_exp, 1), 256);
                    bar();
                }
                let per_row = |threads: usize| {
                    if dev {
                        e.dispatch_indirect(sb, st(11), threads);
                    } else {
                        e.dispatch((er, 1), threads);
                    }
                };
                if on(1) {
                    e.pipe(m.x_half);
                    e.buf(arena, x.x, 0);
                    e.buf(sb, st(3), 1);
                    e.buf(sb, st(4), 2);
                    e.bytes(
                        &Xh {
                            n: h as u32,
                            gather: 1,
                            stride: x.x_stride,
                            _p: 0,
                        },
                        3,
                    );
                    e.buf(sb, st(0), 4);
                    per_row(256);
                    bar();
                }
                // (The grouped kernels take each tile's rows from the tile.)
                let params = |n_out: usize, n_in: usize, s_off: u32| super::MmaParams {
                    n_out: n_out as u32,
                    n_in: n_in as u32,
                    w_off: 0,
                    s_off,
                    rows: if dev { pf.max_rows } else { er } as u32,
                    _p: [0; 3],
                };
                // One grid per tile size (disjoint rows: no barrier between them); `arg`: the
                // first of the device routing's dispatch sizes for these grids.
                let grouped = |pipes: [Id; 3], ep: Id, xh: usize, out: usize, rs: usize, p: &super::MmaParams, arg: usize| {
                    let mut first = 0;
                    for (c, (pipe, n)) in [pipes[1], pipes[0], pipes[2]].into_iter().zip(nt).enumerate() {
                        if dev || n > 0 {
                            e.pipe(pipe);
                            e.buf(ep, 0, 0);
                            e.buf(sb, st(1) + if dev { c * pf.max_tiles } else { first } * 16, 1);
                            e.buf(sb, xh, 2);
                            e.buf(sb, out, 3);
                            e.bytes(p, 4);
                            e.buf(sb, rs, 5);
                            if dev {
                                e.dispatch_indirect(sb, st(11) + (arg + 3 * c) * 4, 128);
                            } else {
                                e.dispatch((p.n_out as usize / 64, n), 128);
                            }
                        }
                        first += n;
                    }
                };
                // Separate gate and up outputs: up's rows after all the gate rows (the most a
                // layer can have when routed on the device).
                let up_at = st(5) + if dev { pf.max_rows } else { er } * mi * 4;
                let split = if x.up.is_some() {
                    (if dev { pf.max_rows } else { er }) as u32
                } else {
                    0
                };
                if on(2) {
                    match x.up {
                        Some((_, rb)) if let Some((pp, ..)) = x.pair => {
                            // Gate and up apart: the up experts' table as buffer 6.
                            let mut q = params(2 * mi, h, x.row_bytes.0);
                            q._p = [mi as u32, rb, x.gelu as u32];
                            e.buf(x.tabs[1], 0, 6);
                            grouped(pp, x.tabs[0], st(3), st(5), st(4), &q, 3);
                        }
                        Some((pu, rb)) => {
                            grouped(x.pipes.0, x.tabs[0], st(3), st(5), st(4), &params(mi, h, x.row_bytes.0), 3);
                            grouped(pu, x.tabs[1], st(3), up_at, st(4), &params(mi, h, rb), 3);
                        }
                        None => match x.pair {
                            // act(g) * u rows of `mi` (the gate / up grid: 32 outputs a threadgroup).
                            Some((pp, w_up, s_up)) => {
                                let mut q = params(2 * mi, h, x.row_bytes.0);
                                q.rows = s_up;
                                q._p = [mi as u32, w_up, x.gelu as u32];
                                grouped(pp, x.tabs[0], st(3), st(5), st(4), &q, 3);
                            }
                            None => {
                                let rows = if x.relu2 { mi } else { 2 * mi };
                                grouped(x.pipes.0, x.tabs[0], st(3), st(5), st(4), &params(rows, h, x.row_bytes.0), 3)
                            }
                        },
                    }
                    bar();
                }
                let lp = |n_in: usize, r: u32, n: usize, xs: u32| PxLoraParams {
                    n_in: n_in as u32,
                    r,
                    n: n as u32,
                    xs,
                    split,
                    gelu: x.gelu as u32,
                    _p: [0; 2],
                };
                // LoRA updates (`lora`): u = A_e (x or act) per row, then the rows' outputs += ...
                let lora_pass = |stk: &XStack, l: &PfXLora, inp: (Id, usize), p: &PxLoraParams, out: usize, two: u32| {
                    e.pipe(l.down);
                    e.buf(consts, stk.a, 0);
                    e.buf(inp.0, inp.1, 1);
                    e.buf(sb, st(0), 2);
                    e.buf(sb, st(9), 3);
                    e.buf(sb, st(10), 4);
                    e.bytes(p, 5);
                    e.dispatch((stk.r as usize, er), 128);
                    e.barrier();
                    e.pipe(l.add);
                    e.buf(sb, st(10), 0);
                    e.buf(consts, stk.bt, 1);
                    e.buf(consts, stk.sc, 2);
                    e.buf(arena, self.strengths.0, 3);
                    e.buf(sb, st(0), 4);
                    e.buf(sb, st(9), 5);
                    e.buf(sb, out, 6);
                    e.bytes(p, 7);
                    e.bytes(&two, 8);
                    let w = if two != 0 { 2 * p.n } else { p.n } as usize;
                    e.dispatch_flat(w, er, 256);
                    e.barrier();
                };
                if all
                    && let Some(l) = &x.lora
                    && let Some(gu) = &l.gate_up
                {
                    lora_pass(gu, l, (arena, x.x), &lp(h, gu.r, mi, x.x_stride), st(5), 1);
                }
                #[repr(C)]
                struct Sh {
                    n: u32,
                    gelu: u32,
                    split: u32,
                    limit: f32,
                }
                if on(3) && x.pair.is_some() {
                    // The pair GEMMs' activations to the down projection's half rows.
                    e.pipe(m.x_half);
                    e.buf(sb, st(5), 0);
                    e.buf(sb, st(6), 1);
                    e.buf(sb, st(7), 2);
                    e.bytes(
                        &Xh {
                            n: mi as u32,
                            gather: 0,
                            stride: mi as u32,
                            _p: 0,
                        },
                        3,
                    );
                    e.buf(sb, st(0), 4);
                    per_row(256);
                    bar();
                } else if on(3) {
                    e.pipe(m.silu_half);
                    e.buf(sb, st(5), 0);
                    e.buf(sb, st(6), 1);
                    e.buf(sb, st(7), 2);
                    e.bytes(
                        &Sh {
                            n: mi as u32,
                            gelu: if x.relu2 { 2 } else { x.gelu as u32 },
                            split,
                            limit: 0.0,
                        },
                        3,
                    );
                    per_row(256);
                    bar();
                }
                if on(4) {
                    grouped(x.pipes.1, x.tabs[2], st(6), st(8), st(7), &params(h, mi, x.row_bytes.1), 12);
                    bar();
                }
                if all
                    && let Some(l) = &x.lora
                    && let Some(dn) = &l.dn
                {
                    lora_pass(dn, l, (sb, st(5)), &lp(mi, dn.r, h, 0), st(8), 0);
                }
                #[repr(C)]
                struct Cb {
                    n: u32,
                    k: u32,
                    ldo: u32,
                    _p: u32,
                }
                if on(5) && x.combine {
                    e.pipe(m.combine);
                    e.buf(sb, st(8), 0);
                    e.buf(sb, st(2), 1);
                    e.buf(arena, x.y, 2);
                    e.bytes(
                        &Cb {
                            n: h as u32,
                            k: x.k as u32,
                            ldo: x.y_stride,
                            _p: x.add as u32,
                        },
                        3,
                    );
                    e.dispatch(((h / 4).div_ceil(64), t), 64);
                }
            }
            MOp::PfGdn {
                rule,
                norm,
                c,
                ba,
                z,
                out,
                state,
                cst,
                norm_w,
                p,
                ts,
                zs,
                eps,
                sigmoid,
            } => {
                // Lanes per state column of the recurrence (`pf_gdn_seq` 4, `pf_gdn_seqP`).
                let lanes = pf_gdn_lanes(m.units);
                let two = (p.hdk == 128 && p.nv <= p.hdk)
                    .then(|| {
                        let seq = match lanes {
                            4 => "pf_gdn_seq".to_string(),
                            l => format!("pf_gdn_seq{l}"),
                        };
                        Some((self.be.named_pipeline("pf_gdn_prep")?, self.be.named_pipeline(&seq)?))
                    })
                    .flatten();
                if let Some((prep, seq)) = two {
                    // Per-token norms and gates in parallel, then the recurrence alone.
                    let gw = 2 * p.key_dim + 2 * p.nv;
                    e.pipe(prep);
                    e.buf(arena, *c, 0);
                    e.buf(arena, *ba, 1);
                    e.buf(arena, pf.tmp, 2);
                    e.buf(consts, *cst, 4);
                    e.bytes(p, 5);
                    e.bytes(&[t as u32, ts[0], ts[1], gw], 6);
                    e.dispatch((p.nk as usize, t), p.hdk as usize);
                    e.barrier();
                    e.pipe(seq);
                    e.buf(arena, *c, 0);
                    e.buf(arena, pf.tmp, 1);
                    e.buf(arena, *out, 2);
                    e.buf(stb[*state].0, stb[*state].1, 3);
                    e.bytes(p, 5);
                    e.bytes(&[t as u32, ts[0], ts[2], gw], 6);
                    e.dispatch((p.nv as usize, p.hdv as usize * lanes / 128), 128);
                } else {
                    e.pipe(*rule);
                    e.buf(arena, *c, 0);
                    e.buf(arena, *ba, 1);
                    e.buf(arena, *out, 2);
                    e.buf(stb[*state].0, stb[*state].1, 3);
                    e.buf(consts, *cst, 4);
                    e.bytes(p, 5);
                    e.bytes(&[t as u32, ts[0], ts[1], ts[2]], 6);
                    e.dispatch((p.nv as usize, p.hdv as usize / 32), p.hdk as usize);
                }
                e.barrier();
                e.pipe(*norm);
                e.buf(arena, *out, 0);
                e.buf(arena, *z, 1);
                e.buf(consts, *norm_w, 2);
                e.bytes(&[*eps, 0.0f32], 3);
                e.bytes(&[ts[2], *zs, p.hdv, *sigmoid as u32], 4);
                e.dispatch((p.nv as usize, t), p.hdv as usize);
            }
            MOp::PfFlash {
                pipe,
                qt,
                threads,
                q,
                out,
                kv,
                gate,
                nh,
                a,
                half,
                alt,
                cache_half,
            } => {
                let mut a = *a;
                a[0] = (pos - self.kv_shift(*kv, &kvb[*kv], pos)) as u32;
                a[1] = t as u32;
                let mma = half.filter(|h| pos + t <= h.2);
                let (pipe, qt, threads) = if mma.is_some() || *cache_half {
                    (*pipe, *qt, *threads)
                } else {
                    *alt
                };
                e.pipe(pipe);
                e.buf(arena, *q, 0);
                e.buf(kvb[*kv].0, 0, 1);
                e.buf(kvb[*kv].1, 0, 2);
                e.buf(arena, *out, 3);
                e.buf(arena, *gate, 4);
                e.bytes(&a, 5);
                if *cache_half {
                    e.buf(kvb[*kv].0, 0, 6);
                    e.buf(kvb[*kv].1, 0, 7);
                } else if let Some((kh, vh, _)) = mma {
                    e.buf(arena, kh, 6);
                    e.buf(arena, vh, 7);
                }
                e.dispatch((t.div_ceil(qt), *nh), threads);
            }
            MOp::PfKvHalf {
                pipe,
                kv,
                kh,
                vh,
                n4,
                window,
                cap,
            } => {
                let lo = if *window > 0 { pos.saturating_sub(*window) } else { 0 };
                if pos > lo && pos + t <= *cap {
                    let shift = self.kv_shift(*kv, &kvb[*kv], pos);
                    e.pipe(*pipe);
                    e.buf(kvb[*kv].0, 0, 0);
                    e.buf(kvb[*kv].1, 0, 1);
                    e.buf(arena, *kh, 2);
                    e.buf(arena, *vh, 3);
                    e.bytes(&[*n4, (lo - shift) as u32], 4);
                    e.dispatch_flat(*n4 as usize, pos - lo, 256);
                }
            }
            MOp::PfAttn {
                pipe,
                grp,
                q,
                out,
                kv,
                gate,
                sel,
                p,
                a,
            } => {
                let mut a = *a;
                a[0] = (pos - self.kv_shift(*kv, &kvb[*kv], pos)) as u32;
                e.pipe(*pipe);
                e.buf(arena, *q, 0);
                e.buf(kvb[*kv].0, 0, 1);
                e.buf(kvb[*kv].1, 0, 2);
                e.buf(arena, *out, 3);
                e.buf(arena, *gate, 4);
                e.bytes(p, 5);
                e.buf(arena, *sel, 6);
                e.bytes(&a, 7);
                e.dispatch((p.nh as usize / grp, t), 256);
            }
            // The tokens in parallel, then the state.
            MOp::GdnConv {
                x,
                out,
                state,
                w,
                dim,
                kc,
                t: Some((_, sx, so)),
                bias,
                ..
            } => {
                let (Some(conv), Some(shift)) = (self.be.named_pipeline("pf_conv"), self.be.named_pipeline("pf_conv_state")) else {
                    return self.encode_multi(e, op, arena, consts, kvb, stb, pos, t);
                };
                e.pipe(conv);
                e.buf(arena, *x, 0);
                e.buf(arena, *out, 1);
                e.buf(stb[*state].0, stb[*state].1, 2);
                e.buf(consts, *w, 3);
                e.bytes(&[*dim, *kc], 4);
                e.bytes(&[t as u32, *sx, *so, bias.is_some() as u32], 5);
                e.buf(consts, bias.unwrap_or(0), 6);
                e.dispatch_flat(*dim as usize, t, 256);
                e.barrier();
                e.pipe(shift);
                e.dispatch_flat(*dim as usize, 1, 256);
            }
            // A threadgroup per token.
            MOp::QsaKey {
                k, kv, w, p, t: Some(cs), ..
            } if self.be.named_pipeline("pf_qsa_key").is_some() => {
                let mut p = *p;
                p.pos = pos as u32;
                p.t = t as u32;
                e.pipe(self.be.named_pipeline("pf_qsa_key").unwrap());
                e.buf(arena, *k, 0);
                e.buf(kvb[*kv].0, 0, 1);
                e.buf(kvb[*kv].1, 0, 2);
                e.buf(consts, *w, 3);
                e.bytes(&p, 4);
                e.buf(arena, *cs, 5);
                e.dispatch((t, 1), p.d as usize);
            }
            // Multi-token matvecs, PF_MV_TOKENS tokens at a time.
            MOp::Mv {
                w,
                w2,
                x,
                y,
                mode,
                gate,
                t: Some(tk),
                ..
            } => {
                let (pipes, sx, sy, sgate) = *tk;
                let w2 = w2.as_ref().unwrap_or(w);
                for b in (0..t).step_by(PF_MV_TOKENS) {
                    let (pipe, nr, threads) = pipes.pick((t - b).min(PF_MV_TOKENS));
                    let p = MvkParams {
                        m: MvParams {
                            n_out: w.n_out as u32,
                            n_in: w.n_in as u32,
                            mode: *mode as u32,
                            rows_per_tg: nr as u32,
                            w_off: w.data_off,
                            s_off: w.scales_off,
                            w2_off: w2.data_off,
                            s2_off: w2.scales_off,
                            o_off: w.offs_off,
                            o2_off: w2.offs_off,
                            gpr: w.gpr,
                            gk: w.gk,
                            ldy: 0,
                            _p: 0,
                        },
                        ntok: (t - b).min(PF_MV_TOKENS) as u32,
                        sx,
                        sy,
                        sgate,
                    };
                    e.pipe(pipe);
                    e.buf(w.data, 0, 0);
                    e.buf(w.scales, 0, 1);
                    e.buf(arena, *x + b * sx as usize * 4, 2);
                    e.buf(arena, *y + b * sy as usize * 4, 3);
                    e.bytes(&p, 4);
                    e.buf(w2.data, 0, 5);
                    e.buf(w2.scales, 0, 6);
                    e.buf(w.offs, 0, 7);
                    e.buf(w2.offs, 0, 8);
                    e.buf(arena, *gate + b * sgate as usize * 4, 9);
                    e.dispatch((w.n_out.div_ceil(nr), 1), threads);
                }
            }
            _ => self.encode_multi(e, op, arena, consts, kvb, stb, pos, t),
        }
    }
}

/// Encodes ops of a step (see `MetalPlan::step`): the range, and replacements for some of its ops
/// (streamed weights bound to this step's wraps).
type EncodeOps<'e> = dyn Fn(&FastEnc, std::ops::Range<usize>, &[(usize, MOp)]) + 'e;

/// Wraps of a streamer's cached parts (routed experts) kept between steps, shared by the plans of
/// the model (`UnitGate::device_state`): unit -> part -> `(span start, span end, buffer, GPU
/// address of the span start)` per span (in the queue's residency set when there is one). A part's wraps go once the streamer no longer
/// caches it (a live wrap the device used keeps the pages wired).
/// A wrapped span of a part: (start, end, buffer, GPU address of the start).
type PartSpan = (usize, usize, Id, u64);

type PartMap = std::collections::HashMap<usize, Vec<PartSpan>>;

/// Resolve an entire selection before updating the residency set. A
/// failed span or address lookup releases all newly wrapped buffers,
/// including the incomplete expert, leaving previously cached ones alone.
fn bind_parts(
    layer: &mut PartMap,
    ids: &[usize],
    resident: bool,
    mut wrap: impl FnMut(usize, &mut Vec<PartSpan>) -> Option<()>,
    mut bind: impl FnMut(usize, &[PartSpan]) -> Option<()>,
    mut release: impl FnMut(Id),
) -> Option<Vec<Id>> {
    let mut fresh = Vec::new();
    let mut buffers = Vec::new();
    let bound = ids.iter().try_for_each(|&e| {
        let (spans, new) = match layer.entry(e) {
            std::collections::hash_map::Entry::Occupied(slot) => (slot.into_mut(), false),
            std::collections::hash_map::Entry::Vacant(slot) => {
                fresh.push(e);
                let spans = slot.insert(Vec::new());
                wrap(e, spans)?;
                (spans, true)
            }
        };
        bind(e, spans)?;
        if !resident || new {
            buffers.extend(spans.iter().map(|s| s.2));
        }
        Some(())
    });
    if bound.is_none() {
        for e in fresh {
            for span in layer.remove(&e).unwrap() {
                release(span.2);
            }
        }
        return None;
    }
    Some(buffers)
}

struct PartWraps {
    map: std::collections::HashMap<usize, PartMap>,
    candidates: Vec<(usize, usize)>,
    release: (MsgVoid, Sel),
    residency: Option<std::sync::Arc<crate::metal::Residency>>,
}
unsafe impl Send for PartWraps {}
unsafe impl Sync for PartWraps {}

impl PartWraps {
    /// Before a layer, check its entries except the current selection.
    /// After a step, check all layers in one batch.
    fn prune(&mut self, gate: &dyn crate::gpu::decode::UnitGate, current: Option<(usize, &[usize])>) {
        let ids = &mut self.candidates;
        ids.clear();
        if let Some((u, active)) = current {
            let Some(layer) = self.map.get(&u) else { return };
            // A tiny cache may contain just this step's selection.
            if layer.len() <= active.len() && layer.keys().all(|p| active.contains(p)) {
                return;
            }
            ids.extend(layer.keys().map(|&p| (u, p)));
        } else {
            for (&u, layer) in &self.map {
                ids.extend(layer.keys().map(|&p| (u, p)));
            }
        }
        if ids.is_empty() {
            return;
        }
        gate.retain_uncached_parts(ids);
        let mut dropped = Vec::new();
        for &(u, p) in ids.iter() {
            if current.is_some_and(|(_, active)| active.contains(&p)) {
                continue;
            }
            if let Some(v) = self.map.get_mut(&u).and_then(|layer| layer.remove(&p)) {
                dropped.extend(v.into_iter().map(|b| b.2));
            }
        }
        if let Some(r) = &self.residency
            && !dropped.is_empty()
        {
            r.update(&dropped, false);
        }
        for b in dropped {
            unsafe { (self.release.0)(b, self.release.1) };
        }
    }
}

impl Drop for PartWraps {
    fn drop(&mut self) {
        let ids: Vec<Id> = self.map.values().flat_map(|l| l.values()).flatten().map(|b| b.2).collect();
        if let Some(r) = &self.residency
            && !ids.is_empty()
        {
            r.update(&ids, false);
        }
        for b in ids {
            unsafe { (self.release.0)(b, self.release.1) };
        }
    }
}

/// A command buffer of a streamed step in flight: the units to leave once it completed (with
/// the wraps of their memory to release), and whether it holds a streamed unit.
struct Flight {
    cb: Id,
    ends: Vec<(usize, Vec<Id>)>,
    streamed: bool,
}

/// Where a streamed step changes command buffers: a unit starts, streamed experts run.
enum Ev {
    Unit(usize),
    Experts(usize),
    End,
}

/// The command buffers of a streamed step (see [`MetalPlan::run_streamed`]).
struct StreamRun<'p, 'b> {
    plan: &'p MetalPlan<'b>,
    gate: &'p dyn crate::gpu::decode::UnitGate,
    flights: std::collections::VecDeque<Flight>,
    /// The open command buffer and encoder, and whether it holds a streamed unit.
    cur: Option<(Id, Id)>,
    streamed: bool,
    /// Units entered and not yet handed to a flight: (unit, end of its ops, its wraps).
    active: Vec<(usize, usize, Vec<Id>)>,
    /// Ops encoded so far.
    pos: usize,
    ok: bool,
    /// OXINFER_METAL_TRACE: GPU seconds of the command buffers, and how many.
    gpu: (f64, usize),
}

impl StreamRun<'_, '_> {
    /// Streamed units in flight at most: each keeps its pages wired until it is left.
    const DEPTH: usize = 2;

    fn enc(&mut self) -> Id {
        if let Some((_, e)) = self.cur {
            return e;
        }
        let f = &self.plan.f;
        let cb = unsafe { (f.msg0)(self.plan.be.queue, f.s_cb) };
        let enc = unsafe { (f.enc_type)(cb, f.s_enc_type, 1) }; // MTLDispatchTypeConcurrent
        self.cur = Some((cb, enc));
        enc
    }

    fn finish(&mut self, fl: Flight) {
        let f = &self.plan.f;
        unsafe {
            // Spin first: the routing of streamed experts waits for one layer's work at a time,
            // and a sleeping wait wakes up late.
            let t = Instant::now();
            while (f.status)(fl.cb, f.s_status) < 4 && t.elapsed() < std::time::Duration::from_millis(20) {
                std::hint::spin_loop();
            }
            (f.void)(fl.cb, f.s_wait);
            self.ok &= waited(self.plan.be, fl.cb, (f.status)(fl.cb, f.s_status));
            if trace() {
                let b = self.plan.be;
                let time: unsafe extern "C" fn(Id, Sel) -> f64 = b.o.msg_send();
                self.gpu.0 += time(fl.cb, b.o.sel(c"GPUEndTime")) - time(fl.cb, b.o.sel(c"GPUStartTime"));
                self.gpu.1 += 1;
            }
        }
        for (u, bufs) in fl.ends {
            for b in bufs {
                unsafe { (f.void)(b, f.s_release) };
            }
            self.gate.end(u);
        }
    }

    /// Commits the open command buffer; leaves what the device finished, and waits while too
    /// many streamed units are in flight.
    fn cut(&mut self) {
        let f = &self.plan.f;
        if let Some((cb, enc)) = self.cur.take() {
            unsafe {
                (f.void)(enc, f.s_end);
                (f.void)(cb, f.s_commit);
            }
            let pos = self.pos;
            let mut ends = Vec::new();
            for a in std::mem::take(&mut self.active) {
                if a.1 <= pos {
                    ends.push((a.0, a.2));
                } else {
                    self.active.push(a);
                }
            }
            self.flights.push_back(Flight {
                cb,
                ends,
                streamed: self.streamed,
            });
            self.streamed = false;
        }
        while let Some(front) = self.flights.front() {
            let busy = self.flights.iter().filter(|fl| fl.streamed).count();
            if busy <= Self::DEPTH && unsafe { (f.status)(front.cb, f.s_status) } < 4 {
                break;
            }
            let fl = self.flights.pop_front().unwrap();
            self.finish(fl);
        }
    }

    fn drain(&mut self) {
        while let Some(fl) = self.flights.pop_front() {
            self.finish(fl);
        }
    }
}

impl MetalPlan<'_> {
    /// Runs ops `..end` of a `t`-token step whose weights partly stream (see `Graph::units`).
    /// Each unit is entered before its ops are encoded and left once the device finished them. A
    /// unit that is not resident gets command buffers of its own and its memory is wrapped for
    /// this step only: the wraps are released when the device is done, so the evictor can drop
    /// the pages, while the device already runs the next units. Streamed experts end the command
    /// buffer before them: once the routing is read back, the chosen experts are read (or found
    /// in the part cache), wrapped (wraps kept while the part cache keeps them) and written to
    /// the op's address tables.
    ///
    /// Once the streamer is gone (the model with it: its mapping too) a step fails.
    fn run_streamed(&self, end: usize, t: usize, encode: &EncodeOps) -> bool {
        let Some(gate) = self.gate.as_ref().and_then(|g| g()) else {
            return false;
        };
        let gate = &*gate;
        let mut events: Vec<(usize, u8, Ev)> = Vec::new();
        for (k, u) in self.units.iter().enumerate() {
            if u.start < end {
                events.push((u.start, 0, Ev::Unit(k)));
            }
        }
        for (j, x) in self.experts.iter().enumerate() {
            if x.mop < end {
                events.push((x.mop, 1, Ev::Experts(j)));
            }
        }
        events.sort_by_key(|e| (e.0, e.1));
        events.push((end, 2, Ev::End));
        let unit_end = |k: usize| self.units.get(k + 1).map_or(end, |n| n.start.min(end));
        let base = self.f.contents(self.arena);
        let pool = unsafe { (self.be.sels.pool_push)() };
        let mut r = StreamRun {
            plan: self,
            gate,
            flights: Default::default(),
            cur: None,
            streamed: false,
            active: Vec::new(),
            pos: 0,
            ok: true,
            gpu: (0.0, 0),
        };
        let mut bound: Vec<(usize, MOp)> = Vec::new();
        // OXINFER_METAL_TRACE: seconds waiting for routing, reading experts, wrapping them; units.
        let mut tm = [0f64; 4];
        let t_run = Instant::now();
        for (p, _, ev) in events {
            if !r.ok {
                break;
            }
            if p > r.pos {
                let enc = r.enc();
                encode(&FastEnc::new(enc, &self.f), r.pos..p, &bound);
                r.pos = p;
            }
            match ev {
                Ev::End => {}
                Ev::Unit(k) => {
                    let u = &self.units[k];
                    if u.spans.is_some() || r.streamed {
                        r.cut();
                        bound.clear();
                    }
                    let tb = Instant::now();
                    gate.begin(u.unit);
                    tm[3] += tb.elapsed().as_secs_f64();
                    r.active.push((u.unit, unit_end(k), Vec::new()));
                    let Some(spans) = &u.spans else { continue };
                    r.streamed = true;
                    let mut bufs: Vec<(usize, usize, Id, usize)> = Vec::new();
                    for &(a, l) in spans {
                        match self.be.wrap_raw(a as *const u8, l) {
                            Some((id, off)) => bufs.push((a, a + l, id, off)),
                            None => r.ok = false,
                        }
                    }
                    r.active.last_mut().unwrap().2.extend(bufs.iter().map(|b| b.2));
                    let ue = unit_end(k);
                    let lo = self.streamed.partition_point(|m| m.mop < u.start);
                    for sm in self.streamed[lo..].iter().take_while(|m| m.mop < ue) {
                        let mut op = self.ops[sm.mop].clone();
                        if let MOp::Mv { w, w2, .. } = &mut op {
                            r.ok &= w.bind(&sm.w, &bufs);
                            if let (Some(w2), Some(a2)) = (w2.as_mut(), sm.w2.as_ref()) {
                                r.ok &= w2.bind(a2, &bufs);
                            }
                        }
                        bound.push((sm.mop, op));
                    }
                }
                Ev::Experts(j) => {
                    let x = &self.experts[j];
                    let t0 = Instant::now();
                    r.cut();
                    r.drain();
                    tm[0] += t0.elapsed().as_secs_f64();
                    if !r.ok {
                        break;
                    }
                    let mut ids: Vec<usize> = Vec::new();
                    for row in 0..t {
                        let sel = unsafe { base.add(x.sel + row * x.sel_stride) } as *const u32;
                        for q in 0..x.k {
                            let e = unsafe { *sel.add(q) } as usize;
                            if e < x.addrs.len() && !ids.contains(&e) {
                                ids.push(e);
                            }
                        }
                    }
                    let t1 = Instant::now();
                    gate.need_parts(x.unit, &ids);
                    let t2 = Instant::now();
                    let res = self.bind_experts(gate, x, &ids);
                    tm[1] += (t2 - t1).as_secs_f64();
                    tm[2] += t2.elapsed().as_secs_f64();
                    let enc = r.enc();
                    match res {
                        Some(res) => FastEnc::new(enc, &self.f).use_resources(&res),
                        None => r.ok = false,
                    }
                    // The rest of a streamed unit (its wraps stay with it until it is left).
                    r.streamed = r.active.iter().any(|a| !a.2.is_empty());
                }
            }
        }
        r.cut();
        r.drain();
        if !self.experts.is_empty() {
            self.sweep_parts(gate);
        }
        for (u, _, bufs) in std::mem::take(&mut r.active) {
            for b in bufs {
                unsafe { (self.f.void)(b, self.f.s_release) };
            }
            gate.end(u);
        }
        unsafe { (self.be.sels.pool_pop)(pool) };
        if trace() {
            eprintln!(
                "[metal streamed step: {:.1} ms, {} command buffers, gpu {:.1} ms; routing waits {:.1}, expert reads {:.1}, expert wraps {:.1}, unit waits {:.1} ms]",
                t_run.elapsed().as_secs_f64() * 1e3,
                r.gpu.1,
                r.gpu.0 * 1e3,
                tm[0] * 1e3,
                tm[1] * 1e3,
                tm[2] * 1e3,
                tm[3] * 1e3
            );
        }
        r.ok
    }

    /// Releases the kept wraps of every part the streamer no longer caches (after a step, so the
    /// parts its layers let go of can leave the page cache before the next step).
    fn sweep_parts(&self, gate: &dyn crate::gpu::decode::UnitGate) {
        let Some(slot) = gate.device_state() else { return };
        let mut g = slot.lock().unwrap();
        let Some(pw) = g.as_mut().and_then(|b| b.downcast_mut::<PartWraps>()) else {
            return;
        };
        pw.prune(gate, None);
    }

    /// Wraps the experts `ids` of `x` (or finds their wraps kept from earlier steps), writes
    /// their entries of the op's address tables, and drops the kept wraps of parts the streamer
    /// no longer caches. Returns the buffers the op reads through the tables.
    fn bind_experts(&self, gate: &dyn crate::gpu::decode::UnitGate, x: &StreamedExperts, ids: &[usize]) -> Option<Vec<Id>> {
        let slot = gate.device_state()?;
        let mut g = slot.lock().unwrap();
        if g.as_ref().is_none_or(|b| !b.is::<PartWraps>()) {
            *g = Some(Box::new(PartWraps {
                map: Default::default(),
                candidates: Vec::new(),
                release: (self.f.void, self.f.s_release),
                residency: self.be.residency.clone(),
            }));
        }
        let pw = g.as_mut().unwrap().downcast_mut::<PartWraps>().unwrap();
        pw.prune(gate, Some((x.unit, ids)));
        let resid = self.be.residency.as_ref();
        let mut buffers = bind_parts(
            pw.map.entry(x.unit).or_default(),
            ids,
            resid.is_some(),
            |e, v| {
                for (a, l) in gate.part_spans(x.unit, e) {
                    let (id, off) = self.be.wrap_raw(a as *const u8, l)?;
                    v.push((a, a + l, id, self.be.buffer_gpu_address(id) + off as u64));
                }
                Some(())
            },
            |e, v| {
                let at = |a: usize| -> Option<u64> {
                    let b = v.iter().find(|b| a >= b.0 && a < b.1)?;
                    Some(b.3 + (a - b.0) as u64)
                };
                for (j, &tab) in x.tabs.iter().enumerate() {
                    if tab.is_null() || (j == 1 && tab == x.tabs[0]) {
                        continue;
                    }
                    let r = x.addrs[e][j];
                    let d = at(r[0])?;
                    let entry = [d, if r[1] != 0 { at(r[1])? } else { d }, if r[2] != 0 { at(r[2])? } else { d }, 0];
                    unsafe { std::ptr::copy_nonoverlapping(entry.as_ptr(), (self.f.contents(tab) as *mut u64).add(4 * e), 4) };
                }
                Some(())
            },
            |id| unsafe { (self.f.void)(id, self.f.s_release) },
        )?;
        // Resident wraps only need registering when they are new.
        if let Some(r) = resid
            && !buffers.is_empty()
        {
            r.update(&buffers, true);
            buffers.clear();
        }
        Some(buffers)
    }
}

impl MetalPlan<'_> {
    /// Encodes op `op` of a one-token plan at position `pos` (`cs`: the step's RoPE rows).
    /// The recurrent states are read from `sti` and written to `stb` (the same but in greedy
    /// chains).
    #[allow(clippy::too_many_arguments)]
    fn encode_one(&self, e: &FastEnc, op: &MOp, kvb: &[KvB], stb: &[(Id, usize)], sti: &[(Id, usize)], pos: usize, cs: &[f32]) {
        let (arena, consts) = (self.arena, self.consts);
        match op {
            MOp::Barrier => e.barrier(),
            // (Multi-token plans only.)
            MOp::BarrierFrom(_) => {}
            MOp::HcPostNorm { .. } => Self::encode_hc_post(e, op, arena, consts, 1),
            MOp::XHalf { .. }
            | MOp::Gemm { .. }
            | MOp::GemmF32 { .. }
            | MOp::AddRows { .. }
            | MOp::PfTopk { .. }
            | MOp::PfExperts(..)
            | MOp::PfGdn { .. }
            | MOp::PfAttn { .. }
            | MOp::PfFlash { .. }
            | MOp::PfKvHalf { .. }
            | MOp::NormHalf { .. }
            | MOp::AddNormHalf { .. }
            | MOp::PfMoeTail { .. }
            | MOp::GluHalf { .. } => unreachable!("prefill op in a one-token plan"),
            MOp::Norm {
                pipe,
                x,
                out,
                w,
                p,
                rows,
                threads,
                ..
            } => {
                e.pipe(*pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, *out, 1);
                e.buf(consts, w.unwrap_or(0), 2);
                e.bytes(p, 3);
                e.dispatch((*rows, 1), e.fit(*threads, 32));
            }
            MOp::Mv {
                pipe,
                nr,
                ks,
                w,
                w2,
                x,
                y,
                mode,
                gate,
                ..
            } => encode_mv(e, *pipe, *nr, *ks, w, w2.as_ref(), (arena, *x), (arena, *y), *mode, (arena, *gate)),
            MOp::Topk {
                pipe,
                logits,
                sel,
                n,
                k,
                scale,
                slow,
                sigmoid,
                all,
                ..
            } => {
                e.pipe(*pipe);
                e.buf(arena, *logits, 0);
                e.buf(arena, *sel, 1);
                e.bytes(&[*n, *k, topk_mode(*sigmoid, scale.is_some(), *all), *slow], 2);
                e.buf(consts, scale.unwrap_or(0), 3);
                e.dispatch((1, 1), e.fit((*n as usize).next_multiple_of(32), 32));
            }
            MOp::Experts {
                pair,
                nr,
                sum,
                tabs,
                fused,
                gelu,
                add,
                g,
                d,
                x,
                sel,
                act,
                y,
                h,
                inter,
                k,
                edit,
                lora,
                relu2,
                route,
                side,
                sum_gate,
                ..
            } => {
                if lora.is_some() {
                    self.encode_xlora(e, op, arena, consts, 1, [0; 4]);
                    return;
                }
                let p = |n_out: usize, n_in: usize, mode: MvMode, q: (u32, u32), r2: usize| MvParams {
                    n_out: n_out as u32,
                    n_in: n_in as u32,
                    mode: mode as u32,
                    rows_per_tg: 1,
                    gpr: q.0,
                    gk: q.1,
                    ldy: *k as u32,
                    _p: r2 as u32,
                    ..Default::default()
                };
                e.pipe(*pair);
                e.buf(tabs[0], 0, 0);
                e.buf(if *fused { tabs[0] } else { tabs[1] }, 0, 1);
                e.buf(arena, *x, 2);
                e.buf(arena, *act, 3);
                let am = if *relu2 {
                    MvMode::Relu2
                } else if *gelu {
                    MvMode::GeluPair
                } else {
                    MvMode::SiluPair
                };
                e.bytes(&p(*inter, *h, am, *g, if *fused { *inter } else { 0 }), 4);
                e.buf(arena, *sel, 5);
                if let Some((logits, n, kk, _)) = route {
                    e.buf(arena, *logits, 6);
                    e.bytes(&[*n, *kk, 0u32, 0u32], 7);
                }
                e.dispatch((*inter / nr[0].0, *k), nr[0].1);
                if let Some(side) = side {
                    self.encode_one(e, side, kvb, stb, sti, pos, cs);
                }
                e.barrier();
                if let Some((pipe, hot, n)) = edit {
                    e.pipe(*pipe);
                    e.buf(arena, *act, 0);
                    e.buf(arena, *hot, 1);
                    e.buf(arena, *sel, 2);
                    e.bytes(&[*n, *inter as u32, *k as u32, 1u32], 3);
                    e.dispatch(((*n as usize).div_ceil(64), 1), 64);
                    e.barrier();
                }
                e.pipe(*sum);
                e.buf(tabs[2], 0, 0);
                e.buf(tabs[2], 0, 1);
                e.buf(arena, *act, 2);
                e.buf(arena, *y, 3);
                let sp = match sum_gate {
                    // (The gate as a float offset from the selection: both in the arena.)
                    Some((gv, _)) => p(
                        *h,
                        *inter,
                        MvMode::SumAddGated,
                        *d,
                        ((*gv as isize - *sel as isize) / 4) as i32 as u32 as usize,
                    ),
                    None => p(*h, *inter, if *add { MvMode::Add } else { MvMode::Store }, *d, 0),
                };
                e.bytes(&sp, 4);
                e.buf(arena, *sel, 5);
                e.dispatch((*h / nr[1].0, 1), nr[1].1);
            }
            MOp::QkRope {
                pipe,
                qkv,
                qo,
                kv,
                qn,
                kn,
                p,
                cs: c0,
                ..
            } => {
                let mut p = *p;
                p.pos = (pos - self.kv_shift(*kv, &kvb[*kv], pos)) as u32;
                p._p[1] = kvb[*kv].2;
                e.pipe(*pipe);
                e.buf(arena, *qkv, 0);
                e.buf(arena, *qo, 1);
                e.buf(kvb[*kv].0, 0, 2);
                e.buf(kvb[*kv].1, 0, 3);
                e.buf(consts, qn.unwrap_or(0), 4);
                e.buf(consts, kn.unwrap_or(0), 5);
                e.bytes(&p, 6);
                e.bytes_slice(&cs[*c0..*c0 + 2 * p.half_rot as usize], 7);
                e.dispatch(((p.nh + 2 * p.nkv) as usize, 1), p.hd as usize);
            }
            MOp::AddNorm {
                pipe,
                y,
                x,
                out,
                wy,
                wn,
                p,
                threads,
                pre,
                ..
            } => {
                e.pipe(*pipe);
                e.buf(arena, *y, 0);
                e.buf(arena, *x, 1);
                e.buf(arena, *out, 2);
                e.buf(consts, *wy, 3);
                e.buf(consts, *wn, 4);
                e.bytes(p, 5);
                if let Some((ev, w0, np)) = pre {
                    e.buf(arena, *ev, 6);
                    e.buf(consts, *w0, 7);
                    e.bytes(np, 8);
                }
                e.dispatch((1, 1), e.fit(*threads, 32));
            }
            MOp::Ew { pipe, a, b, out, n, p, .. } => {
                e.pipe(*pipe);
                e.buf(arena, *a, 0);
                e.buf(arena, *b, 1);
                e.buf(arena, *out, 2);
                e.bytes(p, 3);
                e.bytes(n, 4);
                e.dispatch_flat(*n as usize, 1, 256);
            }
            MOp::PleGate {
                pipe, k, q, v, out, n, hc, ..
            } => {
                e.pipe(*pipe);
                e.buf(arena, *k, 0);
                e.buf(arena, *q, 1);
                e.buf(arena, *v, 2);
                e.buf(arena, *out, 3);
                e.bytes(&[*n, *hc], 4);
                e.dispatch((*hc as usize, 1), e.fit(1024, 32));
            }
            MOp::BlockConv {
                pipe,
                x,
                k,
                base,
                out,
                p,
                ts,
            } => {
                e.pipe(*pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, *k, 1);
                e.buf(consts, *base, 2);
                e.buf(arena, *out, 3);
                e.bytes(p, 4);
                e.bytes(ts, 5);
                e.dispatch(((p[0] as usize).div_ceil(256), 1), e.fit(256, 32));
            }
            MOp::LoopBlend {
                pipe,
                a,
                u,
                v,
                out,
                coef,
                hc,
                p,
                ..
            } => {
                e.pipe(*pipe);
                e.buf(arena, *a, 0);
                e.buf(arena, *u, 1);
                e.buf(arena, *v, 2);
                e.buf(arena, *out, 3);
                e.buf(consts, *coef, 4);
                e.bytes(p, 5);
                e.dispatch((*hc as usize, 1), e.fit(1024, 32));
            }
            MOp::Steer { pipe, x, hot, cold, p } => {
                e.pipe(*pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, *hot, 1);
                e.buf(arena, *cold, 2);
                e.bytes(p, 3);
                e.dispatch((1, 1), e.fit(1024, 32));
            }
            MOp::NeuronEdit { pipe, act, hot, n } => {
                e.pipe(*pipe);
                e.buf(arena, *act, 0);
                e.buf(arena, *hot, 1);
                e.buf(arena, *hot, 2);
                e.bytes(&[*n, 0u32, 0, 0], 3);
                e.dispatch(((*n as usize).div_ceil(64), 1), 64);
            }
            MOp::LoraDown { .. } | MOp::LoraUp { .. } => self.encode_lora(e, op, arena, consts, 1),
            MOp::Fold { pipe, x, out, signs, p } => {
                e.pipe(*pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, *out, 1);
                e.buf(consts, *signs, 2);
                e.bytes(p, 3);
                e.dispatch(((p.n / p.block) as usize, 1), e.fit(p.block.min(1024) as usize, 32));
            }
            MOp::Glu {
                pipe, g, u, out, n, gelu, ..
            } => {
                e.pipe(*pipe);
                e.buf(arena, *g, 0);
                e.buf(arena, *u, 1);
                e.buf(arena, *out, 2);
                e.bytes(&[*n, *gelu], 3);
                e.dispatch_flat(*n as usize, 1, 256);
            }
            MOp::GdnConv {
                pipe,
                x,
                out,
                state,
                w,
                dim,
                kc,
                bias,
                ..
            } => {
                #[repr(C)]
                struct Gc {
                    dim: u32,
                    kc: u32,
                }
                e.pipe(*pipe);
                e.buf(arena, *x, 0);
                e.buf(arena, *out, 1);
                e.buf(stb[*state].0, stb[*state].1, 2);
                e.buf(consts, *w, 3);
                e.bytes(&Gc { dim: *dim, kc: *kc }, 4);
                e.buf(sti[*state].0, sti[*state].1, 5);
                if let Some(b) = bias {
                    e.buf(consts, *b, 6);
                }
                e.dispatch_flat(*dim as usize, 1, 256);
            }
            MOp::Mamba2 {
                pipe,
                xbc,
                z,
                dt,
                out,
                state,
                cst,
                p,
                ..
            } => {
                e.pipe(*pipe);
                e.buf(arena, *xbc, 0);
                e.buf(arena, *z, 1);
                e.buf(arena, *dt, 2);
                e.buf(arena, *out, 3);
                e.buf(stb[*state].0, stb[*state].1, 4);
                e.buf(consts, *cst, 5);
                e.bytes(p, 6);
                e.buf(sti[*state].0, sti[*state].1, 7);
                e.dispatch((p.nh as usize, 1), e.fit(256, 32));
            }
            MOp::GdnRule {
                pipe,
                c,
                z,
                b,
                a,
                out,
                state,
                cst,
                p,
                threads,
                ..
            } => {
                e.pipe(*pipe);
                e.buf(arena, *c, 0);
                e.buf(arena, *z, 1);
                e.buf(arena, *b, 2);
                e.buf(arena, *a, 3);
                e.buf(arena, *out, 4);
                e.buf(stb[*state].0, stb[*state].1, 5);
                e.buf(consts, *cst, 6);
                e.bytes(p, 7);
                e.buf(sti[*state].0, sti[*state].1, 8);
                e.dispatch((p.nv as usize, 1), *threads as usize);
            }
            MOp::QsaKey {
                pipe, k, kv, w, p, cs: c0, ..
            } => {
                let mut p = *p;
                p.pos = pos as u32;
                e.pipe(*pipe);
                e.buf(arena, *k, 0);
                e.buf(kvb[*kv].0, 0, 1);
                e.buf(kvb[*kv].1, 0, 2);
                e.buf(consts, *w, 3);
                e.bytes(&p, 4);
                e.bytes_slice(&cs[*c0..*c0 + 2 * p.half_rot as usize], 5);
                e.dispatch((1, 1), p.d as usize);
            }
            MOp::QsaScore {
                pipe,
                lanes,
                q,
                kv,
                w,
                p,
                top,
                cs: c0,
                scores,
                ..
            } => {
                let nb = (pos + 1) / p.r as usize;
                if nb > *top {
                    let mut p = *p;
                    p.pos = pos as u32;
                    e.pipe(*pipe);
                    e.buf(arena, *q, 0);
                    e.buf(kvb[*kv].1, 0, 1);
                    e.buf(consts, *w, 2);
                    e.buf(arena, *scores, 3);
                    e.bytes(&p, 4);
                    e.bytes_slice(&cs[*c0..*c0 + 2 * p.half_rot as usize], 5);
                    e.dispatch_flat(nb * lanes, 1, 256);
                }
            }
            MOp::QsaTopk {
                pipe, scores, sel, top, r, ..
            } => {
                let nb = (pos + 1) / r;
                if nb > *top {
                    e.pipe(*pipe);
                    e.buf(arena, *scores, 0);
                    e.buf(arena, *sel, 1);
                    e.bytes(&[0, *top as u32, *r as u32, pos as u32], 2);
                    e.dispatch((1, 1), e.fit(1024, 32));
                }
            }
            MOp::Attn {
                grp,
                pipe,
                narrow,
                combine,
                q,
                out,
                kv,
                gate,
                window,
                p,
                threads,
                hd,
                sel,
                rope,
                v,
                ..
            } => {
                let shift = self.kv_shift(*kv, &kvb[*kv], pos);
                let mut p = *p;
                p.len = (pos + 1 - shift) as u32;
                p.lo = (window.map_or(0, |w| (pos + 1).saturating_sub(w)) - shift) as u32;
                let mut pipe = *pipe;
                if let Some(sl) = qsa_list(sel, pos) {
                    (pipe, p.len, p.lo) = (sl.0, sl.2 as u32, 0);
                    e.buf(arena, sl.1, 7);
                }
                // Keys per threadgroup: one pass of its 8 SIMD-groups (256 keys) at least, so
                // long contexts spread over up to ATTN_MAX_SPLIT threadgroups per head.
                let n = (p.len - p.lo) as usize;
                let chunk = n.div_ceil(ATTN_MAX_SPLIT).next_multiple_of(256).max(256);
                p.nsplit = n.div_ceil(chunk) as u32;
                p.chunk = chunk as u32;
                let av = v
                    .as_deref()
                    .filter(|_| sel.is_none() || qsa_list(sel, pos).is_none())
                    .and_then(|v| v.choose(*grp, n, rope.is_some(), p.nh as usize));
                let mut grp = *grp;
                if let Some(r) = rope {
                    (pipe, grp) = attn_narrow(r.pipe, grp, &r.narrow, n);
                    let mut rp = r.p;
                    rp.pos = (pos - shift) as u32;
                    rp._p[1] = kvb[*kv].2;
                    // (Without rotated dimensions the table is empty and the kernel reads
                    // none of it: a word of zeros then, a declared buffer must be bound.)
                    match &cs[r.cs..r.cs + 2 * rp.half_rot as usize] {
                        [] => e.bytes(&0u32, 7),
                        table => e.bytes_slice(table, 7),
                    }
                    e.bytes(&rp, 8);
                    e.buf(consts, r.qn.unwrap_or(0), 9);
                    e.buf(consts, r.kn.unwrap_or(0), 10);
                    e.buf(arena, r.qo, 11);
                } else if sel.is_none() {
                    (pipe, grp) = attn_narrow(pipe, grp, narrow, n);
                }
                if let Some((vp, vg, chunk, ns)) = av {
                    (pipe, grp) = (vp, vg);
                    p.chunk = chunk as u32;
                    p.nsplit = ns as u32;
                    e.buf(
                        arena,
                        self.part + self.part_stride - ATTV_CNT * 4,
                        if rope.is_some() { 12 } else { 7 },
                    );
                }
                e.pipe(pipe);
                e.buf(arena, rope.as_ref().map_or(*q, |r| r.qkv), 0);
                e.buf(kvb[*kv].0, 0, 1);
                e.buf(kvb[*kv].1, 0, 2);
                e.buf(arena, *out, 3);
                e.buf(arena, gate.unwrap_or(0), 4);
                e.bytes(&p, 5);
                e.buf(arena, self.part, 6);
                e.dispatch((p.nh as usize / grp, p.nsplit as usize), *threads);
                if p.nsplit > 1 && av.is_none() {
                    e.barrier();
                    e.pipe(*combine);
                    e.buf(arena, self.part, 0);
                    e.buf(arena, *out, 1);
                    e.buf(arena, gate.unwrap_or(0), 2);
                    e.bytes(&p, 3);
                    e.bytes(hd, 4);
                    e.dispatch((p.nh as usize, 1), e.fit(256, 32));
                }
            }
        }
    }
}

impl MetalPlan<'_> {
    /// [`DecodePlan::step_rows`]: the ops of a multi-token step over `rows.len()` tokens, but for
    /// those that touch a KV cache (the attention inputs and the attention), encoded per row on
    /// the row's own caches at its own position, as a one-token step of it at that position
    /// would split them. QSA's ops (Qwen4) are a session's too: each row's indexer key into its
    /// own indexer cache, its block scores and their selection, and its attention over the
    /// positions selected, with the kernels and the dispatches of a one-token step at its
    /// position. `capture`: the rows' captured values too (`[rows, n]`,
    /// [`DecodePlan::step_rows_capture`]).
    fn step_rows_impl(
        &self,
        rows: &mut [crate::gpu::decode::Row],
        hidden: &mut [f32],
        logits: Option<&mut [f32]>,
        capture: Option<&mut [f32]>,
        mut spares: Option<&mut [Vec<&mut [f32]>]>,
    ) -> bool {
        let b = rows.len();
        let halves: usize = self.rope_halves.iter().sum();
        if b == 0
            || b > self.tokens
            || self.tokens < 2
            || self.pf.is_some()
            || self.gate.is_some()
            || self.params.is_some()
            || hidden.len() < b * self.hidden.1
            || logits.as_ref().is_some_and(|l| self.logits.is_none_or(|(_, n)| l.len() < b * n))
            || capture.as_ref().is_some_and(|c| self.capture.is_none_or(|(_, n)| c.len() < b * n))
            || rows.iter().any(|r| {
                r.kv.len() != self.kv.len()
                    || r.rope_cs.len() != 2 * halves
                    || r.x.len() != self.n_input
                    || self.input2.is_some_and(|(_, n)| r.x2.len() != n)
                    || r.states.len() != self.states.len()
                    || r.states.iter().zip(&self.states).any(|(a, &n)| a.len() != n)
                    || r.pos + 1 > self.max_len
            })
        {
            return false;
        }
        // Ops tying a step's tokens together, or of other kinds of plans: not batched.
        if self.ops.iter().any(|op| {
            matches!(
                op,
                MOp::GdnConv { t: None, .. }
                    | MOp::GdnRule { t: None, .. }
                    | MOp::Mamba2 { t: None, .. }
                    | MOp::QsaKey { t: None, .. }
                    | MOp::QsaScore { t: None, .. }
                    | MOp::QsaScore { sel: None, .. }
                    | MOp::QsaTopk { .. }
                    | MOp::Attn { block: Some(_), .. }
                    | MOp::QkRope { half: Some(_), .. }
            )
        }) {
            return false;
        }
        let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        // The rows' device slots (distinct sessions), their caches brought up to date.
        if spares.as_ref().is_some_and(|sp| {
            sp.iter()
                .any(|s| s.len() != self.states.len() || s.iter().zip(&self.states).any(|(a, &n)| a.len() != n))
        }) {
            return false;
        }
        let aside = spares.is_some();
        let mut mss: Vec<*mut MetalSlot> = Vec::with_capacity(b);
        for (j, r) in rows.iter_mut().enumerate() {
            let ms: *mut MetalSlot = self.slot_of(r.slot);
            if mss.contains(&ms) {
                return false;
            }
            // SAFETY: each pointer is a distinct slot, borrowed from its row for this call.
            if !self.sync_kv(unsafe { &mut *ms }, r.kv, r.pos, 1)
                || !self.wrap_states(unsafe { &mut *ms }, r.states)
                || spares
                    .as_deref_mut()
                    .is_some_and(|sp| !self.wrap_spare(unsafe { &mut *ms }, &sp[j]))
            {
                return false;
            }
            mss.push(ms);
        }
        // Each row's recurrent states (wrapped in place: the device updates the host's, or
        // with `spares` writes the new ones to the row's second set).
        let bufs = |w: &[(usize, usize, Option<Buf>)]| -> Vec<(Id, usize)> {
            w.iter()
                .map(|(_, _, b)| b.as_ref().map_or((std::ptr::null_mut(), 0), |b| (b.id, b.offset_bytes)))
                .collect()
        };
        let stbs: Vec<Vec<(Id, usize)>> = mss.iter().map(|&m| bufs(&unsafe { &*m }.states)).collect();
        let stos: Vec<Vec<(Id, usize)>> = match aside {
            true => mss.iter().map(|&m| bufs(&unsafe { &*m }.spare)).collect(),
            false => stbs.clone(),
        };
        let arena = self.arena;
        let base = self.f.contents(arena);
        // The rows' inputs into the arena (again before the step runs a second time).
        let load = || {
            for (j, r) in rows.iter().enumerate() {
                unsafe {
                    std::ptr::copy_nonoverlapping(r.x.as_ptr(), base.add(self.input + j * self.strides[0]) as *mut f32, self.n_input);
                    if let Some((off, n)) = self.input2 {
                        std::ptr::copy_nonoverlapping(r.x2.as_ptr(), base.add(off + j * self.strides[3]) as *mut f32, n);
                    }
                }
                // Row j of each RoPE table (`tokens` rows reserved per table).
                let (mut src, mut dst) = (0, self.rope_off);
                for &half in &self.rope_halves {
                    unsafe {
                        std::ptr::copy_nonoverlapping(r.rope_cs[src..].as_ptr(), base.add(dst + j * 2 * half * 4) as *mut f32, 2 * half)
                    };
                    src += 2 * half;
                    dst += self.tokens * 2 * half * 4;
                }
            }
            for (i, st) in self.strengths.1.iter().enumerate() {
                // SAFETY: the plan reserved one float per strength at this offset of the arena.
                unsafe { *(base.add(self.strengths.0) as *mut f32).add(i) = st.get() };
            }
        };
        load();
        let want_logits = logits.is_some() && self.logits.is_some();
        let end = if want_logits { self.ops.len() } else { self.head_from };
        let kvbs: Vec<Vec<KvB>> = mss.iter().map(|&m| unsafe { &*m }.kv.iter().map(KvMirror::kvb).collect()).collect();
        let poss: Vec<usize> = rows.iter().map(|r| r.pos).collect();
        let consts = self.consts;
        let indirect = if self.be.residency.is_some() { &[][..] } else { &self.indirect[..] };
        let encode = |e: &FastEnc, range: std::ops::Range<usize>| {
            e.use_resources(indirect);
            for op in &self.ops[range] {
                if !dec_only(op) {
                    continue;
                }
                match op {
                    MOp::QkRope { .. } | MOp::Attn { .. } => {
                        for (j, (kvb, &pos)) in kvbs.iter().zip(&poss).enumerate() {
                            self.encode_row(e, op, arena, consts, kvb, pos, j);
                        }
                    }
                    MOp::GdnConv { .. } | MOp::GdnRule { .. } | MOp::Mamba2 { .. } => {
                        for (j, (sto, sti)) in stos.iter().zip(&stbs).enumerate() {
                            self.encode_row_rec(e, op, arena, consts, sto, sti, j);
                        }
                    }
                    MOp::QsaKey { .. } | MOp::QsaScore { .. } => self.encode_rows_qsa(e, op, arena, consts, &kvbs, &poss),
                    _ => self.encode_multi(e, op, arena, consts, &[], &[], 0, b),
                }
            }
        };
        // A small first command buffer, so that the GPU starts while the rest is encoded.
        let at = |from: usize| (from..end).find(|&i| matches!(self.ops[i], MOp::Barrier)).unwrap_or(end);
        let cut = at(end / 16);
        let parts = [0..cut, cut..end];
        if pf_prof() {
            // Each op in a command buffer of its own, its GPU time added up by kind (printed
            // every 16 steps).
            static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            for i in (0..end).filter(|&i| !matches!(self.ops[i], MOp::Barrier) && dec_only(&self.ops[i])) {
                let (ok, g) = run_concurrent(self.be, &self.f, std::slice::from_ref(&(i..i + 1)), encode);
                if !ok {
                    rows_failed(&mss);
                    return false;
                }
                pf_note(format!("{b} rows {}", op_kind(&self.ops[i])), g);
            }
            if STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 16 == 15 {
                pf_report();
                pf_reset();
            }
        } else {
            let (mut ok, _) = run_concurrent(self.be, &self.f, &parts, encode);
            if !ok && aside {
                // (Each row's states are whole, its rows of the caches written by position:
                // again, the step that did not fail.)
                load();
                ok = run_concurrent(self.be, &self.f, &parts, encode).0;
            }
            if !ok {
                // (With the states written aside nothing of a row is half written: the
                // caller steps each alone. Else every row's slot is told.)
                if !aside {
                    rows_failed(&mss);
                }
                return false;
            }
        }
        let h = self.hidden.1;
        unsafe {
            for j in 0..b {
                std::ptr::copy_nonoverlapping(
                    base.add(self.hidden.0 + j * self.strides[1]) as *const f32,
                    hidden[j * h..].as_mut_ptr(),
                    h,
                );
            }
            pass_ran(&mut hidden[..b * h]);
            if let (Some(l), Some((off, n))) = (logits, self.logits)
                && want_logits
            {
                for j in 0..b {
                    super::par_copy(l[j * n..].as_mut_ptr(), base.add(off + j * self.strides[2]) as *const f32, n);
                }
                make_wrong(&mut l[..b * n]);
            }
            if let (Some(c), Some((off, n))) = (capture, self.capture) {
                for j in 0..b {
                    std::ptr::copy_nonoverlapping(base.add(off + j * self.strides[4]) as *const f32, c[j * n..].as_mut_ptr(), n);
                }
            }
        }
        // Each row's new keys and values back to its host caches.
        for (j, r) in rows.iter_mut().enumerate() {
            // SAFETY: as above.
            let ms = unsafe { &mut *mss[j] };
            for (i, (m, c)) in ms.kv.iter_mut().zip(r.kv.iter_mut()).enumerate() {
                let row = self.kv[i].0 * self.kv[i].1;
                unsafe { m.push_to(&self.f, c, r.pos, 1, row) };
                m.synced = r.pos + 1;
                c.kept = c.len;
            }
        }
        true
    }

    /// A recurrent op of [`Self::step_rows_impl`] for row `j` alone: the one-token kernel (that of
    /// a one-token step, so the row gets its bits) on row `j` of the plan's token rows and on the
    /// row's own states, read from `sti` and written to `stb` (the same, or the row's second
    /// set).
    #[allow(clippy::too_many_arguments)]
    fn encode_row_rec(&self, e: &FastEnc, op: &MOp, arena: Id, consts: Id, stb: &[(Id, usize)], sti: &[(Id, usize)], j: usize) {
        match op {
            MOp::GdnConv {
                pipe,
                x,
                out,
                state,
                w,
                dim,
                kc,
                t: tk,
                bias,
            } => {
                let (_, sx, so) = tk.expect("multi-token conv");
                #[repr(C)]
                struct Gc {
                    dim: u32,
                    kc: u32,
                }
                e.pipe(*pipe);
                e.buf(arena, *x + j * sx as usize * 4, 0);
                e.buf(arena, *out + j * so as usize * 4, 1);
                e.buf(stb[*state].0, stb[*state].1, 2);
                e.buf(consts, *w, 3);
                e.bytes(&Gc { dim: *dim, kc: *kc }, 4);
                e.buf(sti[*state].0, sti[*state].1, 5);
                if let Some(b) = bias {
                    e.buf(consts, *b, 6);
                }
                e.dispatch_flat(*dim as usize, 1, 256);
            }
            MOp::Mamba2 {
                pipe,
                xbc,
                z,
                dt,
                out,
                state,
                cst,
                p,
                t: tk,
                ..
            } => {
                let [_, sx, sz, so] = tk.expect("multi-token mamba2").1;
                let (sx, sz, so) = (j * sx as usize * 4, j * sz as usize * 4, j * so as usize * 4);
                e.pipe(*pipe);
                e.buf(arena, *xbc + sx, 0);
                e.buf(arena, *z + sz, 1);
                e.buf(arena, *dt + sz, 2);
                e.buf(arena, *out + so, 3);
                e.buf(stb[*state].0, stb[*state].1, 4);
                e.buf(consts, *cst, 5);
                e.bytes(p, 6);
                e.buf(sti[*state].0, sti[*state].1, 7);
                e.dispatch((p.nh as usize, 1), e.fit(256, 32));
            }
            MOp::GdnRule {
                pipe,
                c,
                z,
                b,
                a,
                out,
                state,
                cst,
                p,
                threads,
                t: tk,
            } => {
                let (_, sc, sp, so) = tk.expect("multi-token delta rule");
                let (sc, sp, so) = (j * sc as usize * 4, j * sp as usize * 4, j * so as usize * 4);
                e.pipe(*pipe);
                e.buf(arena, *c + sc, 0);
                e.buf(arena, *z + sp, 1);
                e.buf(arena, *b + sp, 2);
                e.buf(arena, *a + sp, 3);
                e.buf(arena, *out + so, 4);
                e.buf(stb[*state].0, stb[*state].1, 5);
                e.buf(consts, *cst, 6);
                e.bytes(p, 7);
                e.buf(sti[*state].0, sti[*state].1, 8);
                e.dispatch((p.nv as usize, 1), *threads as usize);
            }
            _ => unreachable!("not a recurrent op"),
        }
    }

    /// A QSA op of [`Self::step_rows_impl`] over the rows (`kvbs`: each row's caches, `poss`: its
    /// position): the kernels of a one-token step of each row. The indexer key of a row goes
    /// into its own indexer cache at its position (pooled when it ends a block, with the RoPE
    /// row of the block's first position); the rows past the budget score their blocks into
    /// rows of the score region (as many at a time as it holds, each as long as the longest)
    /// and select from them after a barrier.
    fn encode_rows_qsa(&self, e: &FastEnc, op: &MOp, arena: Id, consts: Id, kvbs: &[Vec<KvB>], poss: &[usize]) {
        match op {
            MOp::QsaKey {
                pipe, k, kv, w, p, t: tk, ..
            } => {
                let cs = tk.expect("multi-token indexer keys");
                for (j, (kvb, &pos)) in kvbs.iter().zip(poss).enumerate() {
                    let mut p = *p;
                    p.pos = pos as u32;
                    p.t = 1;
                    e.pipe(*pipe);
                    e.buf(arena, *k + j * p.k_stride as usize * 4, 0);
                    e.buf(kvb[*kv].0, 0, 1);
                    e.buf(kvb[*kv].1, 0, 2);
                    e.buf(consts, *w, 3);
                    e.bytes(&p, 4);
                    e.buf(arena, cs + j * p.cs_stride as usize * 4, 5);
                    e.dispatch((1, 1), p.d as usize);
                }
            }
            MOp::QsaScore {
                pipe,
                lanes,
                q,
                kv,
                w,
                p,
                top,
                scores,
                t: tk,
                sel,
                ..
            } => {
                let (sq, region, cs) = tk.expect("multi-token indexer scores");
                let (topk, sel, sl) = sel.expect("multi-token indexer selection");
                let r = p.r as usize;
                let nb = |j: usize| (poss[j] + 1) / r;
                let past: Vec<usize> = (0..poss.len()).filter(|&j| nb(j) > *top).collect();
                let ss = past.iter().map(|&j| nb(j)).max().unwrap_or(0).next_multiple_of(64) * 4;
                let group = region.checked_div(ss).unwrap_or(1).max(1);
                for (gi, rows) in past.chunks(group).enumerate() {
                    if gi > 0 {
                        e.barrier();
                    }
                    for (s, &j) in rows.iter().enumerate() {
                        let mut p = *p;
                        p.pos = poss[j] as u32;
                        e.pipe(*pipe);
                        e.buf(arena, *q + j * sq, 0);
                        e.buf(kvbs[j][*kv].1, 0, 1);
                        e.buf(consts, *w, 2);
                        e.buf(arena, *scores + s * ss, 3);
                        e.bytes(&p, 4);
                        e.buf(arena, cs + j * 2 * p.half_rot as usize * 4, 5);
                        e.dispatch_flat(nb(j) * lanes, 1, 256);
                    }
                    e.barrier();
                    for (s, &j) in rows.iter().enumerate() {
                        e.pipe(topk);
                        e.buf(arena, *scores + s * ss, 0);
                        e.buf(arena, sel + j * sl, 1);
                        e.bytes(&[0, *top as u32, r as u32, poss[j] as u32], 2);
                        e.dispatch((1, 1), e.fit(1024, 32));
                    }
                }
            }
            _ => unreachable!("not a QSA op"),
        }
    }

    /// An op of [`Self::step_rows_impl`] that touches a KV cache, for row `j` alone: its caches
    /// `kvb`, its position `pos`.
    #[allow(clippy::too_many_arguments)]
    fn encode_row(&self, e: &FastEnc, op: &MOp, arena: Id, consts: Id, kvb: &[KvB], pos: usize, j: usize) {
        match op {
            MOp::QkRope {
                qkv,
                qo,
                kv,
                qn,
                kn,
                p,
                t: tk,
                ..
            } => {
                let (pipe, sq, so, cs) = tk.expect("multi-token rope");
                let mut p = *p;
                p.pos = (pos - self.kv_shift(*kv, &kvb[*kv], pos)) as u32;
                p._p[0] = 0;
                p._p[1] = kvb[*kv].2;
                e.pipe(pipe);
                e.buf(arena, *qkv + j * sq as usize * 4, 0);
                e.buf(arena, *qo + j * so as usize * 4, 1);
                e.buf(kvb[*kv].0, 0, 2);
                e.buf(kvb[*kv].1, 0, 3);
                e.buf(consts, qn.unwrap_or(0), 4);
                e.buf(consts, kn.unwrap_or(0), 5);
                e.bytes(&p, 6);
                e.buf(arena, cs + j * 2 * p.half_rot as usize * 4, 7);
                e.bytes(&[sq, so, 2 * p.half_rot, 0u32], 8);
                // (No half rows from a row's step, `_p[0]` 0; the two buffers the kernel
                // declares for them are bound all the same, as in the multi-token pass.)
                e.buf(arena, 0, 9);
                e.buf(arena, 0, 10);
                e.dispatch(((p.nh + 2 * p.nkv) as usize, 1), p.hd as usize);
            }
            MOp::Attn {
                grp,
                pipe,
                narrow,
                combine,
                q,
                out,
                kv,
                gate,
                window,
                p,
                threads,
                hd,
                t: tk,
                sel,
                v,
                ..
            } => {
                let (sq, so, sg) = tk.expect("multi-token attention");
                // As a one-token step at `pos` splits it; under QSA past the budget, over the
                // positions the row's selection lists.
                let list = qsa_list(sel, pos);
                let len = pos + 1;
                let lo = window.map_or(0, |w| len.saturating_sub(w));
                let shift = self.kv_shift(*kv, &kvb[*kv], pos);
                let mut p = *p;
                p.len = (len - shift) as u32;
                p.lo = (lo - shift) as u32;
                let mut pipe = *pipe;
                if let (Some(sl), Some(s)) = (list, sel) {
                    (pipe, p.len, p.lo) = (sl.0, sl.2 as u32, 0);
                    e.buf(arena, sl.1 + j * s.4, 7);
                }
                let n = (p.len - p.lo) as usize;
                let chunk = n.div_ceil(ATTN_MAX_SPLIT).next_multiple_of(256).max(256);
                p.nsplit = n.div_ceil(chunk) as u32;
                p.chunk = chunk as u32;
                let part = self.part + j * self.part_stride;
                let gt = gate.map_or(0, |g| g + j * sg);
                let av = v.as_deref().and_then(|v| v.choose(*grp, n, false, p.nh as usize));
                let mut grp = *grp;
                if sel.is_none() {
                    (pipe, grp) = attn_narrow(pipe, grp, narrow, n);
                }
                if let Some((vp, vg, chunk, ns)) = av {
                    (pipe, grp) = (vp, vg);
                    p.chunk = chunk as u32;
                    p.nsplit = ns as u32;
                    e.buf(arena, part + self.part_stride - ATTV_CNT * 4, 7);
                }
                e.pipe(pipe);
                e.buf(arena, *q + j * sq, 0);
                e.buf(kvb[*kv].0, 0, 1);
                e.buf(kvb[*kv].1, 0, 2);
                e.buf(arena, *out + j * so, 3);
                e.buf(arena, gt, 4);
                e.bytes(&p, 5);
                e.buf(arena, part, 6);
                e.dispatch((p.nh as usize / grp, p.nsplit as usize), *threads);
                if p.nsplit > 1 && av.is_none() {
                    e.barrier();
                    e.pipe(*combine);
                    e.buf(arena, part, 0);
                    e.buf(arena, *out + j * so, 1);
                    e.buf(arena, gt, 2);
                    e.bytes(&p, 3);
                    e.bytes(hd, 4);
                    e.dispatch((p.nh as usize, 1), e.fit(256, 32));
                }
            }
            _ => unreachable!("not a KV op"),
        }
    }
}

impl DecodePlan for MetalPlan<'_> {
    fn greedy(&self, slot: &mut Slot, g: crate::gpu::decode::Greedy) -> Option<usize> {
        self.chain_impl(slot, g, None, None)
    }

    fn greedy_capture(&self, slot: &mut Slot, g: crate::gpu::decode::Greedy, capture: &mut Vec<f32>) -> Option<usize> {
        self.chain_impl(slot, g, Some(capture), None)
    }

    fn sampled(
        &self,
        slot: &mut Slot,
        g: crate::gpu::decode::Greedy,
        samp: &crate::sampler::DeviceSampling,
        draw: &mut dyn FnMut(usize) -> f32,
    ) -> Option<usize> {
        self.chain_impl(slot, g, None, Some((samp, draw)))
    }

    fn step_rows(&self, rows: &mut [crate::gpu::decode::Row], hidden: &mut [f32], logits: Option<&mut [f32]>) -> bool {
        self.step_rows_impl(rows, hidden, logits, None, None)
    }

    fn step_rows_capture(
        &self,
        rows: &mut [crate::gpu::decode::Row],
        hidden: &mut [f32],
        logits: Option<&mut [f32]>,
        capture: &mut [f32],
    ) -> bool {
        self.step_rows_impl(rows, hidden, logits, Some(capture), None)
    }

    fn tokens(&self) -> usize {
        self.tokens
    }

    fn replay_recurrent(&self, slot: &mut Slot, states: &mut [&mut [f32]], keep: usize) -> bool {
        if self.tokens < 2 || keep == 0 || keep > self.tokens || self.ops.iter().any(|o| matches!(o, MOp::Mamba2 { .. })) {
            return false;
        }
        let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        let Some(ms) = slot
            .0
            .as_mut()
            .and_then(|b| b.downcast_mut::<MetalSlot>())
            .filter(|m| m.plan == self.id)
        else {
            return false;
        };
        if states.len() != self.states.len() || !self.wrap_states(ms, states) {
            return false;
        }
        let stb: Vec<(Id, usize)> = ms
            .states
            .iter()
            .map(|(_, _, b)| b.as_ref().map_or((std::ptr::null_mut(), 0), |b| (b.id, b.offset_bytes)))
            .collect();
        let ops: Vec<&MOp> = self
            .ops
            .iter()
            .filter(|o| matches!(o, MOp::GdnConv { .. } | MOp::GdnRule { .. }))
            .collect();
        let indirect = if self.be.residency.is_some() { &[][..] } else { &self.indirect[..] };
        let (ok, _) = run_concurrent(self.be, &self.f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
            e.use_resources(indirect);
            for op in &ops {
                self.encode_multi(e, op, self.arena, self.consts, &[], &stb, 0, keep);
                e.barrier();
            }
        });
        ok
    }

    fn step(&self, slot: &mut Slot, s: Step) -> bool {
        self.step_impl(slot, s, None)
    }

    fn steps_aside(&self) -> bool {
        !self.states.is_empty() && self.pf.is_none() && states_aside()
    }

    fn step_aside(&self, slot: &mut Slot, s: Step, spare: &mut [&mut [f32]]) -> bool {
        if self.tokens != 1 || !self.steps_aside() || s.t != 1 {
            return false;
        }
        self.step_impl(slot, s, Some(spare))
    }

    fn step_rows_aside(
        &self,
        rows: &mut [crate::gpu::decode::Row],
        spares: &mut [Vec<&mut [f32]>],
        hidden: &mut [f32],
        logits: Option<&mut [f32]>,
    ) -> bool {
        if !self.steps_aside() || spares.len() != rows.len() {
            return false;
        }
        self.step_rows_impl(rows, hidden, logits, None, Some(spares))
    }
}

impl MetalPlan<'_> {
    /// [`DecodePlan::step`], or with `spare` [`DecodePlan::step_aside`]: the one-token step
    /// reads the recurrent states where they are and writes the new ones to `spare`, and a
    /// step the device fails runs again from the same inputs, once.
    fn step_impl(&self, slot: &mut Slot, mut s: Step, spare: Option<&mut [&mut [f32]]>) -> bool {
        let t_start = Instant::now();
        let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        let t_locked = Instant::now();
        let t = s.t;
        if t == 0
            || t > self.tokens
            || s.kv.len() != self.kv.len()
            || s.rope_cs.len() != 2 * t * self.rope_halves.iter().sum::<usize>()
            || s.x.len() != t * self.n_input
            || self.input2.is_some_and(|(_, n)| s.x2.len() != t * n)
            || s.hidden.len() < t * self.hidden.1
            || s.capture
                .as_ref()
                .is_some_and(|c| self.capture.is_none_or(|(_, n)| c.len() < t * n))
            || s.states.len() != self.states.len()
            || s.states.iter().zip(&self.states).any(|(a, &n)| a.len() != n)
            || spare
                .as_ref()
                .is_some_and(|sp| sp.len() != self.states.len() || sp.iter().zip(&self.states).any(|(a, &n)| a.len() != n))
            || s.pos + t > self.max_len
        {
            return false;
        }
        let aside = spare.is_some();
        let ms = self.slot_of(slot);
        let pos = s.pos;
        if !self.sync_kv(ms, s.kv, pos, t) {
            return false;
        }
        let t_kv = Instant::now();
        if !self.wrap_states(ms, s.states) || spare.is_some_and(|sp| !self.wrap_spare(ms, sp)) {
            return false;
        }
        let bufs = |w: &[(usize, usize, Option<Buf>)]| -> Vec<(Id, usize)> {
            w.iter()
                .map(|(_, _, b)| b.as_ref().map_or((std::ptr::null_mut(), 0), |b| (b.id, b.offset_bytes)))
                .collect()
        };
        let stb = bufs(&ms.states);
        // (Where a one-token step writes the new states: beside them, or over them.)
        let sto = if aside { bufs(&ms.spare) } else { stb.clone() };
        let t_synced = Instant::now();
        let arena = self.arena;
        let base = self.f.contents(arena);
        let (h, ni) = (self.hidden.1, self.n_input);
        match (self.params, s.params) {
            (Some(((_, hn), (_, cn))), Some((hot, cold, _))) if hot.len() == hn && cold.len() == cn => {}
            (None, None) => {}
            _ => return false,
        }
        // The step's inputs into the arena (again before a step runs a second time: the
        // first run wrote over what it read).
        let load = || {
            for j in 0..t {
                unsafe {
                    std::ptr::copy_nonoverlapping(s.x[j * ni..].as_ptr(), base.add(self.input + j * self.strides[0]) as *mut f32, ni)
                };
                if let Some((off, n)) = self.input2 {
                    unsafe { std::ptr::copy_nonoverlapping(s.x2[j * n..].as_ptr(), base.add(off + j * self.strides[3]) as *mut f32, n) };
                }
            }
            if self.tokens > 1 {
                // The per-token RoPE rows, table by table (`tokens` rows reserved per table).
                let (mut src, mut dst) = (0, self.rope_off);
                for &half in &self.rope_halves {
                    let n = t * 2 * half;
                    unsafe { std::ptr::copy_nonoverlapping(s.rope_cs[src..].as_ptr(), base.add(dst) as *mut f32, n) };
                    src += n;
                    dst += self.tokens * 2 * half * 4;
                }
            }
            if let (Some(((ho, hn), (co, cn))), Some((hot, cold, key))) = (self.params, s.params) {
                unsafe { std::ptr::copy_nonoverlapping(hot.as_ptr(), base.add(ho) as *mut f32, hn) };
                if self.params_key.load(Ordering::Relaxed) != key {
                    unsafe { std::ptr::copy_nonoverlapping(cold.as_ptr(), base.add(co) as *mut f32, cn) };
                    self.params_key.store(key, Ordering::Relaxed);
                }
            }
            for (i, st) in self.strengths.1.iter().enumerate() {
                // SAFETY: the plan reserved one float per strength at this offset of the arena.
                unsafe { *(base.add(self.strengths.0) as *mut f32).add(i) = st.get() };
            }
        };
        load();
        let want_logits = s.logits.is_some() && self.logits.is_some();
        let end = if want_logits { self.ops.len() } else { self.head_from };
        let kvb: Vec<KvB> = ms.kv.iter().map(KvMirror::kvb).collect();
        let consts = self.consts;
        let cs = s.rope_cs;
        // The first part is small, so the GPU starts while the rest is encoded.
        let at = |from: usize| (from..end).find(|&i| matches!(self.ops[i], MOp::Barrier)).unwrap_or(end);
        static SPLITS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
        let splits = SPLITS.get_or_init(|| {
            std::env::var("OXINFER_DEC_SPLITS")
                .ok()
                .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
                .unwrap_or_else(|| vec![16])
        });
        let mut parts = Vec::new();
        let mut from = 0;
        for &d in splits {
            let s = at((end / d.max(1)).max(from));
            parts.push(from..s);
            from = s;
        }
        parts.push(from..end);
        let indirect = if self.be.residency.is_some() { &[][..] } else { &self.indirect[..] };
        // Prefill plans: the routing of the MoE layer being encoded.
        let pf_run = std::cell::Cell::new((0usize, [0usize; 3]));
        // Encodes the ops of `range`, those listed in `bound` replaced (streamed weights bound to
        // this step's wraps).
        let encode = |e: &FastEnc, range: std::ops::Range<usize>, bound: &[(usize, MOp)]| {
            e.use_resources(indirect);
            for i in range {
                let op = bound.iter().find(|b| b.0 == i).map_or(&self.ops[i], |b| &b.1);
                if !dec_only(op) {
                    continue;
                }
                if self.pf.is_some() {
                    // OXINFER_PF_SKIP=xhalf,norm,... (timing experiments only: wrong results):
                    // leaves these kinds of prefill ops out.
                    static SKIP: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
                    if let Some(sk) = SKIP.get_or_init(|| std::env::var("OXINFER_PF_SKIP").ok()) {
                        let k = match op {
                            MOp::Barrier => "barrier",
                            MOp::Norm { .. } | MOp::NormHalf { .. } | MOp::AddNormHalf { .. } | MOp::PfMoeTail { .. } => "norm",
                            MOp::XHalf { .. } => "xhalf",
                            MOp::Gemm { .. } | MOp::GemmF32 { .. } => "gemm",
                            MOp::Glu { .. } | MOp::GluHalf { .. } | MOp::Ew { .. } => "glu",
                            MOp::QkRope { .. } => "qkrope",
                            MOp::PfFlash { .. } | MOp::PfAttn { .. } => "attn",
                            _ => "other",
                        };
                        if sk.split(',').any(|x| x == k) {
                            continue;
                        }
                    }
                    self.encode_pf(e, op, arena, consts, &kvb, &stb, pos, t, &pf_run);
                    continue;
                }
                if self.tokens > 1 {
                    self.encode_multi(e, op, arena, consts, &kvb, &stb, pos, t);
                    continue;
                }
                self.encode_one(e, op, &kvb, &sto, &stb, pos, cs);
            }
        };
        // The new keys and values go back to the host caches (scratch ones stay on the device,
        // to be overwritten), each layer's as soon as the command buffer with the last op using
        // its cache has completed, while the GPU runs the rest of the pass.
        let mut kv_last = vec![0usize; self.kv.len()];
        for (i, op) in self.ops[..end].iter().enumerate() {
            if let MOp::QkRope { kv, .. }
            | MOp::Attn { kv, .. }
            | MOp::QsaKey { kv, .. }
            | MOp::QsaScore { kv, .. }
            | MOp::PfFlash { kv, .. }
            | MOp::PfAttn { kv, .. } = op
            {
                kv_last[*kv] = i + 1;
            }
        }
        let scratch = s.scratch;
        if scratch {
            for m in ms.kv.iter_mut() {
                m.synced = pos;
            }
        }
        let mut kv_done = vec![scratch; self.kv.len()];
        let host_kv = &mut *s.kv;
        let kv_shape = &self.kv;
        let f = &self.f;
        let mut sync_kv = |upto: usize| {
            for (i, (m, c)) in ms.kv.iter_mut().zip(host_kv.iter_mut()).enumerate() {
                if kv_done[i] || kv_last[i] > upto {
                    continue;
                }
                kv_done[i] = true;
                let row = kv_shape[i].0 * kv_shape[i].1;
                unsafe { m.push_to(f, c, pos, t, row) };
                m.synced = pos + t;
                c.kept = c.len;
            }
        };
        let (ok, gpu) = 'run: {
            if self.gate.is_some() {
                let mut ok = self.run_streamed(end, t, &encode);
                if !ok && aside {
                    load();
                    ok = self.run_streamed(end, t, &encode);
                }
                (ok, 0.0)
            } else if let Some(pf) = &self.pf {
                // One command buffer up to each MoE layer, whose routing is read back first (unless
                // it is routed on the device).
                let mut from = 0;
                let mut ok = true;
                if pf_prof() {
                    for i in 0..end {
                        let op = &self.ops[i];
                        if matches!(op, MOp::Barrier) {
                            continue;
                        }
                        if let MOp::PfExperts(x, _) = op
                            && pf.route.is_none()
                        {
                            match self.pf_route(pf, &pf.experts[*x], t) {
                                Some(r) => pf_run.set(r),
                                None => break 'run (false, 0.0),
                            }
                        }
                        let kind = op_kind(op);
                        let (o, g) = run_concurrent(self.be, &self.f, std::slice::from_ref(&(i..i + 1)), |e, r| encode(e, r, &[]));
                        if !o {
                            break 'run (false, 0.0);
                        }
                        pf_note(kind, g);
                    }
                    from = end;
                    // Each chunk's GPU time by kind of op.
                    eprintln!("[prefill chunk of {t} tokens on the GPU, op by op:]");
                    pf_report();
                    pf_reset();
                }
                // (Routed on the device: no stops.)
                let stops: Vec<(usize, usize)> = (from..end)
                    .filter_map(|i| match self.ops[i] {
                        MOp::PfExperts(x, _) if pf.route.is_none() => Some((i, x)),
                        _ => None,
                    })
                    .collect();
                for (i, x) in stops {
                    {
                        if i > from {
                            let done = from;
                            ok &= run_concurrent_then(
                                self.be,
                                &self.f,
                                std::slice::from_ref(&(from..i)),
                                |e, r| encode(e, r, &[]),
                                |p| {
                                    if p.is_none() {
                                        sync_kv(done)
                                    }
                                },
                            )
                            .0;
                        }
                        match ok.then(|| self.pf_route(pf, &pf.experts[x], t)).flatten() {
                            Some(r) => pf_run.set(r),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                        from = i;
                    }
                }
                if ok && from < end {
                    // In PF_PARTS command buffers (cut at barriers), for the caches' copies.
                    let np = std::env::var("OXINFER_PF_PARTS")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(PF_PARTS);
                    // Plus a cut after the last op using a KV cache, so that every cache is copied
                    // while the GPU runs the rest (the last layer's feed-forward, the head).
                    let mut cuts: Vec<usize> = (1..np).map(|d| from + (end - from) * d / np).collect();
                    cuts.push(kv_last.iter().copied().max().unwrap_or(0));
                    cuts.sort_unstable();
                    let mut parts: Vec<std::ops::Range<usize>> = Vec::with_capacity(np + 1);
                    for c in cuts {
                        let start = parts.last().map_or(from, |r| r.end);
                        let cut = at(c.max(start));
                        if cut > start && cut < end {
                            parts.push(start..cut);
                        }
                    }
                    parts.push(parts.last().map_or(from, |r| r.end)..end);
                    let first = from;
                    ok &= run_concurrent_then(
                        self.be,
                        &self.f,
                        &parts,
                        |e, r| encode(e, r, &[]),
                        |p| match p {
                            None => sync_kv(first),
                            Some(j) => sync_kv(parts[j].end),
                        },
                    )
                    .0;
                }
                (ok, 0.0)
            } else if let Some(every) = dec_prof() {
                for i in 0..end {
                    let op = &self.ops[i];
                    if matches!(op, MOp::Barrier | MOp::BarrierFrom(_)) || !dec_only(op) {
                        continue;
                    }
                    let (kind, bytes) = dec_kind(op);
                    let kind = format!("t{t} {kind}");
                    let (o, g) = run_concurrent(self.be, &self.f, std::slice::from_ref(&(i..i + 1)), |e, r| encode(e, r, &[]));
                    if !o {
                        break 'run (false, 0.0);
                    }
                    dec_note(kind, g, bytes);
                }
                dec_step_done(t, every);
                (true, 0.0)
            } else {
                let mut r = run_concurrent(self.be, &self.f, &parts, |e, r| encode(e, r, &[]));
                if !r.0 && aside {
                    // The states it read are whole and its rows of the caches are written
                    // by position: again, the step that did not fail.
                    load();
                    r = run_concurrent(self.be, &self.f, &parts, |e, r| encode(e, r, &[]));
                }
                r
            }
        };
        if !ok {
            // The device had started: the rows a completed part gave the host caches go (a pass
            // run again would append them twice, every later row one position off), the device
            // copies count as written from `pos` on, and the caller is told that the recurrent
            // states, updated in place, may hold a part of the pass (`slot_take_failed`).
            for (m, c) in ms.kv.iter_mut().zip(s.kv.iter_mut()) {
                c.truncate(pos);
                m.synced = m.synced.min(pos);
            }
            if aside {
                // (The states are those before the step: nothing is half written. But the
                // step failed twice, and a step on the CPU would not round as the device's.)
                crate::gpu::pass_lost("a decode step failed a second time when run again (the recurrent states are as before it)");
            }
            ms.failed = true;
            return false;
        }
        let t_ran = Instant::now();
        let _ = gpu;
        unsafe {
            if self.strides[1] == h * 4 && t * h >= 1 << 18 {
                // Contiguous rows of a prefill chunk (MBs): in parallel.
                super::par_copy(s.hidden.as_mut_ptr(), base.add(self.hidden.0) as *const f32, t * h);
            } else {
                for j in 0..t {
                    std::ptr::copy_nonoverlapping(
                        base.add(self.hidden.0 + j * self.strides[1]) as *const f32,
                        s.hidden[j * h..].as_mut_ptr(),
                        h,
                    );
                }
            }
            if let (Some(l), Some((off, n))) = (s.logits.as_deref_mut(), self.logits)
                && want_logits
            {
                let n = n.min(l.len() / t);
                for j in 0..t {
                    super::par_copy(l[j * n..].as_mut_ptr(), base.add(off + j * self.strides[2]) as *const f32, n);
                }
            }
            if let (Some(c), Some((off, n))) = (s.capture, self.capture) {
                if self.strides[4] == n * 4 {
                    // Contiguous rows (prefill captures: up to hundreds of MB), in parallel.
                    super::par_copy(c.as_mut_ptr(), base.add(off) as *const f32, t * n);
                } else {
                    for j in 0..t {
                        std::ptr::copy_nonoverlapping(base.add(off + j * self.strides[4]) as *const f32, c[j * n..].as_mut_ptr(), n);
                    }
                }
            }
        }
        sync_kv(usize::MAX);
        pass_ran(&mut s.hidden[..t * h]);
        if let Some(l) = s.logits.as_deref_mut() {
            make_wrong(l);
        }
        if trace() {
            eprintln!(
                "[metal decode step: sync {:.0} us (lock {:.0}, kv {:.0}), run {:.0} us, read back {:.0} us]",
                (t_synced - t_start).as_secs_f64() * 1e6,
                (t_locked - t_start).as_secs_f64() * 1e6,
                (t_kv - t_locked).as_secs_f64() * 1e6,
                (t_ran - t_synced).as_secs_f64() * 1e6,
                t_ran.elapsed().as_secs_f64() * 1e6
            );
        }
        true
    }
}

impl MetalPlan<'_> {
    /// One or two passes in flight. Pass k embeds the previous token (initially
    /// `first`) and writes its own choice into slot k % 2. The host reads that
    /// slot and commits the pass's KV rows while pass k + 1 runs. Three copies of
    /// recurrent states keep the committed state intact through a discarded pass.
    fn chain_impl(
        &self,
        slot: &mut Slot,
        g: crate::gpu::decode::Greedy,
        mut capture: Option<&mut Vec<f32>>,
        samp: Option<(&crate::sampler::DeviceSampling, &mut dyn FnMut(usize) -> f32)>,
    ) -> Option<usize> {
        use crate::generate::Chain;
        let ch = self.chain.as_ref()?;
        let (sample, mut draw) = match samp {
            Some((ds, draw)) => (Some(ChainSample::new(self.be, ch, ds)?), Some(draw)),
            None => (None, None),
        };
        // Captured values: the plan's capture rows, copied at the end of each pass to the
        // pass's copy (`ChainDev::cap`).
        let cap = match (&capture, ch.cap, self.capture) {
            (None, ..) => None,
            (Some(_), Some(c), Some((off, n))) => Some((c, off, n)),
            _ => return None,
        };
        let crate::gpu::decode::Greedy {
            pos: pos0,
            first,
            max,
            rope_cs,
            kv,
            states,
            states_kept: _,
            on,
        } = g;
        let max = max.min(self.max_len.saturating_sub(pos0));
        if max == 0
            || self.tokens != 1
            || self.gate.is_some()
            || self.pf.is_some()
            || kv.len() != self.kv.len()
            || states.len() != self.states.len()
            || states.iter().zip(&self.states).any(|(a, &n)| a.len() != n)
            || ch.alt.len() != states.len()
        {
            return None;
        }
        let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        let ms = self.slot_of(slot);
        if !self.sync_kv(ms, kv, pos0, max.min(CHAIN_ROOM)) || !self.wrap_states(ms, states) {
            return None;
        }
        let (be, f, arena) = (self.be, &self.f, self.arena);
        let base = f.contents(arena);
        for (i, st) in self.strengths.1.iter().enumerate() {
            // SAFETY: the plan reserved one float per strength at this offset of the arena.
            unsafe { *(base.add(self.strengths.0) as *mut f32).add(i) = st.get() };
        }
        let slot_ptr = |k: usize| unsafe { (base as *mut u32).add(ch.tok + k % 2) };
        // SAFETY: the token slots are the plan's, no pass of it runs.
        unsafe { *slot_ptr(1) = first };
        let host_st: Vec<(Id, usize)> = ms
            .states
            .iter()
            .map(|(_, _, b)| b.as_ref().map_or((std::ptr::null_mut(), 0), |b| (b.id, b.offset_bytes)))
            .collect();
        let alt_st: Vec<(Id, usize)> = ch.alt.iter().map(|&b| (b, 0)).collect();
        let alt2_st: Vec<(Id, usize)> = ch.alt2.iter().map(|&b| (b, 0)).collect();
        let copies = [&host_st, &alt_st, &alt2_st];
        let end = self.ops.len();
        // As a step's: a small first command buffer.
        let at = |from: usize| (from..end).find(|&i| matches!(self.ops[i], MOp::Barrier)).unwrap_or(end);
        let cut = at(end / 16);
        let parts = [0..cut, cut..end];
        let indirect = if be.residency.is_some() { &[][..] } else { &self.indirect[..] };
        let retain: Msg0 = be.o.msg_send();
        let s_retain = be.o.sel(c"retain");
        let (vocab, lx) = (ch.logits.1, ch.logits.0);
        if let Some(s) = sample {
            // SAFETY: the plan is locked and no pass has been submitted yet.
            unsafe { s.reset_seen(base, vocab, s.ds) };
        }
        // A cut may need the host's choice after the next pass has already
        // marked two more tokens seen. Keep only the committed history for replay.
        let mut seen = sample.filter(|s| s.pick.cut.is_some() && s.ds.penalized()).map(|s| s.ds.clone());
        let submit = |k: usize, kvb: &[KvB], host: bool| -> Vec<Id> {
            let pos = pos0 + k;
            let cs = rope_cs(pos);
            // Pass k reads copy k % 3 of the recurrent states and writes the next.
            let (si, so) = (copies[k % 3], copies[(k + 1) % 3]);
            unsafe {
                let pool = (be.sels.pool_push)();
                let mut cbs = Vec::with_capacity(parts.len());
                for (pi, r) in parts.iter().enumerate() {
                    let cb = (f.msg0)(be.queue, f.s_cb);
                    let enc = (f.enc_type)(cb, f.s_enc_type, 1); // MTLDispatchTypeConcurrent
                    let e = FastEnc::new(enc, f);
                    e.use_resources(indirect);
                    if pi == 0 {
                        for p in &ch.emb {
                            let mut p = *p;
                            p.tok = (ch.tok + (k + 1) % 2) as u32;
                            e.pipe(ch.embed);
                            e.buf(arena, 0, 0);
                            e.bytes(&p, 1);
                            e.dispatch(((p.n as usize / 32).div_ceil(64), 1), 64);
                        }
                        e.barrier();
                    }
                    for i in r.clone() {
                        if !dec_only(&self.ops[i]) {
                            continue;
                        }
                        self.encode_one(&e, &self.ops[i], kvb, so, si, pos, &cs);
                    }
                    if pi + 1 == parts.len() {
                        let ap = AmP {
                            n: vocab as u32,
                            x: lx as u32,
                            part: ch.part as u32,
                            tok: (ch.tok + k % 2) as u32,
                        };
                        e.barrier();
                        if let Some((c, off, n)) = cap {
                            e.pipe(ch.copy);
                            e.buf(arena, off, 0);
                            e.buf(arena, c + (k % 2) * n * 4, 1);
                            e.bytes(&(n as u32), 2);
                            e.dispatch_flat(n, 1, 256);
                        }
                        if let Some(s) = sample {
                            s.encode(&e, arena, ch, k, host);
                        } else {
                            e.pipe(ch.amax_part);
                            e.buf(arena, 0, 0);
                            e.bytes(&ap, 1);
                            e.dispatch((vocab.div_ceil(1024), 1), e.fit_pow2(256, 32));
                            e.barrier();
                            e.pipe(ch.amax_fin);
                            e.buf(arena, 0, 0);
                            e.bytes(&ap, 1);
                            e.dispatch((1, 1), e.fit(1024, 32));
                        }
                    }
                    (f.void)(enc, f.s_end);
                    (f.void)(cb, f.s_commit);
                    retain(cb, s_retain);
                    cbs.push(cb);
                }
                (be.sels.pool_pop)(pool);
                cbs
            }
        };
        let wait = |cbs: &[Id]| -> bool {
            let mut ok = true;
            for &cb in cbs {
                unsafe {
                    (f.void)(cb, f.s_wait);
                    ok &= waited(be, cb, (f.status)(cb, f.s_status));
                }
            }
            ok
        };
        let release = |cbs: Vec<Id>| {
            for cb in cbs {
                unsafe { (f.void)(cb, f.s_release) };
            }
        };
        let mut kvb: Vec<KvB> = ms.kv.iter().map(KvMirror::kvb).collect();
        type Queue = std::collections::VecDeque<(usize, Vec<Id>)>;
        // Queues pass k, growing the device KV copies first if they are full (the passes in
        // flight finish first: the copy takes the rows they wrote).
        let mut push = |q: &mut Queue, k: usize, ms: &mut MetalSlot, kvb: &mut Vec<KvB>, ok: &mut bool, host: bool| {
            let need = pos0 + k + 1;
            // (A ring's rows of positions before `need - ring` are written over.)
            for m in ms.kv.iter_mut() {
                m.hi = m.hi.max(need);
            }
            if ms.kv.iter().any(|m| m.cap < need && !m.full()) {
                for (_, cbs) in q.iter() {
                    *ok &= wait(cbs);
                }
                for (i, m) in ms.kv.iter_mut().enumerate() {
                    if m.cap < need && !m.full() {
                        *ok &= self.grow_mirror(m, self.kv[i].0 * self.kv[i].1, pos0 + k, need + CHAIN_ROOM);
                    }
                }
                *kvb = ms.kv.iter().map(KvMirror::kvb).collect();
            }
            if let (Some(s), Some(draw)) = (sample, &mut draw)
                && s.pick.inv_t > 0.0
            {
                // SAFETY: pass k - 2 is complete before this slot is reused.
                unsafe { *(base as *mut f32).add(s.pick.uni + k % 2) = draw(k) };
            }
            q.push_back((k, submit(k, kvb, host)));
        };
        let mut q: Queue = Queue::new();
        let (mut sub, mut kept, mut stopped, mut last, mut ok) = (0usize, 0usize, false, false, true);
        let (mut ahead_at, mut retry_at, mut host_draws, mut replayed) = (0, 0, 0, 0);
        // An unbounded nucleus may put thousands of candidates in the
        // first draw. Learn whether it fits before queuing a second pass.
        let probe = sample.is_some_and(|s| {
            s.pick
                .cut
                .is_some_and(|(k, top_p, min_p)| (k == 0 || k as usize >= vocab) && top_p < 1.0 && min_p == 0.0)
        });
        while sub < max.min(if probe { 1 } else { 2 }) {
            push(&mut q, sub, ms, &mut kvb, &mut ok, false);
            sub += 1;
        }
        let mut gpu_us: Vec<f64> = Vec::new();
        while let Some((k, cbs)) = q.pop_front() {
            ok &= wait(&cbs);
            if trace() {
                let time: unsafe extern "C" fn(Id, Sel) -> f64 = be.o.msg_send();
                let (s0, s1) = (be.o.sel(c"GPUStartTime"), be.o.sel(c"GPUEndTime"));
                // SAFETY: completed command buffers.
                let (a, b) = unsafe { (time(cbs[0], s0), time(*cbs.last().unwrap(), s1)) };
                gpu_us.push((b - a) * 1e6);
            }
            release(cbs);
            if !ok || stopped {
                continue;
            }
            kept = k + 1;
            let pos = pos0 + k;
            for (i, (m, c)) in ms.kv.iter_mut().zip(kv.iter_mut()).enumerate() {
                let row = self.kv[i].0 * self.kv[i].1;
                // SAFETY: pass k has completed; its keys and values are in row `pos` of the copies.
                unsafe { m.push_to(f, c, pos, 1, row) };
                m.synced = pos + 1;
                c.kept = c.len;
            }
            if let (Some(out), Some((c, _, n))) = (capture.as_deref_mut(), cap) {
                // SAFETY: pass k has completed; pass k + 1 writes the other copy, and pass k + 2,
                // which writes this one, is queued only after `on` below.
                let src = unsafe { std::slice::from_raw_parts(base.add(c + (k % 2) * n * 4) as *const f32, n) };
                out.extend_from_slice(src);
            }
            // SAFETY: pass k has completed. Pass k + 1 writes the other slot.
            let guessed = unsafe { *slot_ptr(k) };
            let fallback = sample.and_then(|s| unsafe { s.fallback(base, vocab, k, k < retry_at) });
            host_draws += usize::from(fallback.is_some());
            let chosen = fallback.unwrap_or(guessed);
            let action = on(pass_chose(chosen, vocab));
            if let Some(ds) = &mut seen {
                ds.observe(chosen);
            }
            if (k < retry_at || chosen != guessed) && action != Chain::Stop && !last && k + 1 < max {
                // The cut exceeded the on-device candidate capacity. Replay
                // an already queued pass with the same uniform, then hold
                // off on queuing ahead for eight draws. Another miss in
                // that interval means a broad distribution. Skip the sort
                // for the next few draws, keeping the penalty on Metal.
                if k >= retry_at {
                    if k < ahead_at && q.is_empty() {
                        retry_at = k + 8;
                    }
                    ahead_at = k + 8;
                }
                let next = if let Some((next, cbs)) = q.pop_front() {
                    ok &= wait(&cbs);
                    release(cbs);
                    if !ok {
                        break;
                    }
                    Some(next)
                } else {
                    None
                };
                // SAFETY: no passes are in flight. The next pass reads this
                // slot and its input state is still the output of pass k.
                unsafe {
                    *slot_ptr(k) = chosen;
                    if let (Some(s), Some(ds)) = (sample, &seen) {
                        s.reset_seen(base, vocab, ds);
                    }
                }
                if let Some(next) = next {
                    q.push_back((next, submit(next, &kvb, false)));
                    replayed += 1;
                }
            }
            match action {
                Chain::Go => {
                    while !last && sub < max && q.len() < 1 + usize::from(k >= ahead_at) {
                        push(&mut q, sub, ms, &mut kvb, &mut ok, sub < retry_at);
                        sub += 1;
                    }
                }
                Chain::Last => last = true,
                Chain::Stop => stopped = true,
            }
        }
        if kept % 3 != 0 && !alt_st.is_empty() {
            // The kept passes' states are in the second or the third copy: back to the host's
            // (on the device; on the host after a pass failed, or if that copy fails too:
            // the copies are the device's own buffers, in the host's memory).
            let from = copies[kept % 3];
            let copied = ok
                && run_concurrent(be, f, std::slice::from_ref(&(0..1)), |e, _| {
                    for ((a, h), &n) in from.iter().zip(&host_st).zip(&self.states) {
                        e.pipe(ch.copy);
                        e.buf(a.0, a.1, 0);
                        e.buf(h.0, h.1, 1);
                        e.bytes(&(n as u32), 2);
                        e.dispatch_flat(n, 1, 256);
                    }
                })
                .0;
            if !copied {
                for (a, st) in from.iter().zip(states.iter_mut()) {
                    // SAFETY: no pass is in flight; the copy holds `st.len()` floats.
                    unsafe { super::par_copy(st.as_mut_ptr(), f.contents(a.0).add(a.1) as *const f32, st.len()) };
                }
            }
        }
        if !ok {
            // A pass of the chain failed. The passes before it are kept: their tokens went to
            // `on` and their rows to the host caches, which hold nothing of the failed pass
            // nor of the one queued after it; the device copies count as written from there,
            // and the recurrent states are the kept passes' (above). The caller's loop goes on
            // from the last token given, in one-token steps; with none given the chain did
            // not happen.
            for m in ms.kv.iter_mut() {
                m.synced = m.synced.min(pos0 + kept);
            }
            if kept == 0 {
                return None;
            }
        }
        if !gpu_us.is_empty() {
            if sample.is_some() {
                eprintln!("[metal chain sampling: {host_draws} host draws, {replayed} replays]");
            }
            gpu_us.sort_by(f64::total_cmp);
            eprintln!(
                "[metal chain: {} passes, gpu us per pass: min {:.0}, median {:.0}, p90 {:.0}]",
                gpu_us.len(),
                gpu_us[0],
                gpu_us[gpu_us.len() / 2],
                gpu_us[gpu_us.len() * 9 / 10]
            );
        }
        Some(kept)
    }
}

#[cfg(test)]
impl MetalBackend {
    /// One token's routed experts through the decode kernels of `MOp::Experts`, on the
    /// checkpoint's layout (`mvx_*`, `tiled` None) or on tiled copies (`tiled_experts`,
    /// `mvxt_*` of that geometry, see [`XT_GEOS`]): the activations of the `route`'s slots and
    /// the output. None where the format has no such kernels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_experts_once(
        &self,
        gate: &[WeightRef],
        up: Option<&[WeightRef]>,
        down: &[WeightRef],
        (h, mi): (usize, usize),
        gelu: bool,
        x: &[f32],
        route: &[(usize, f32)],
        tiled: Option<(usize, usize)>,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.decode_experts_rows(gate, up, down, (h, mi), gelu, x, &[route], tiled, false, false, false)
    }

    /// [`Self::decode_experts_once`] of several tokens (x rows of `h`, a route each, all of k
    /// slots): a dispatch per token of the one-token kernels, the sums (`batched`) in one
    /// dispatch of the several-token kernel (`_bsum`, multi-token plans' `MOp::Experts`). The
    /// tokens' activations (k mi each) and outputs (h each), one after the other.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_experts_rows(
        &self,
        gate: &[WeightRef],
        up: Option<&[WeightRef]>,
        down: &[WeightRef],
        (h, mi): (usize, usize),
        gelu: bool,
        x: &[f32],
        routes: &[&[(usize, f32)]],
        tiled: Option<(usize, usize)>,
        batched: bool,
        short: bool,
        split: bool,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        use crate::quant::PageVec;
        let nt = routes.len();
        let (fg, fd) = (MvFmt::of(&gate[0])?, MvFmt::of(&down[0])?);
        if tiled.is_some() && (fg.tiled_kernel_types().is_none() || fd.tiled_kernel_types().is_none()) {
            return None;
        }
        let fused = up.is_none();
        let g_rows = if fused { 2 * mi } else { mi };
        let rb = |w: &WeightRef| match w {
            WeightRef::Gguf(g) => g.row_bytes() as u32,
            _ => 0,
        };
        let mut bufs: Vec<Buf> = Vec::new();
        let wrap = |p: *const u8, n: usize, bufs: &mut Vec<Buf>| -> Option<(Id, u64)> {
            let b = self.wrap(p, n)?;
            let a = self.gpu_address(&b);
            let id = b.id;
            bufs.push(b);
            Some((id, a))
        };
        // Per projection: its table (EPX rows) and row bytes, flagged when tiled.
        let projs: Vec<(&[WeightRef], usize, usize)> = [Some((gate, g_rows, h)), up.map(|u| (u, mi, h)), Some((down, h, mi))]
            .into_iter()
            .flatten()
            .collect();
        let mut tabs: Vec<(PageVec<u64>, Id, u32)> = Vec::new();
        for &(ws, n_out, n_in) in &projs {
            let mut tab = PageVec::<u64>::zeroed((4 * ws.len()).next_multiple_of(512));
            let mut ids = Vec::new();
            for (e, w) in ws.iter().enumerate() {
                let WeightRef::Gguf(g) = w else { return None };
                let (id, a) = wrap(g.data.as_ptr(), g.data.len(), &mut bufs)?;
                ids.push(id);
                tab[4 * e..4 * e + 4].copy_from_slice(&[a, a, a, 0]);
            }
            let (tid, _) = wrap(tab.as_ptr() as *const u8, tab.len() * 8, &mut bufs)?;
            let mut q = rb(&ws[0]);
            if tiled.is_some() {
                let (id, base, mb) = self.tiled_experts(ws, n_out, n_in, tid, 4, &ids, false, Some(true))?;
                bufs.push(Buf { id, offset_bytes: 0 });
                for e in 0..ws.len() {
                    let a = base + (e * mb) as u64;
                    tab[4 * e..4 * e + 4].copy_from_slice(&[a, a, a, 0]);
                }
                q |= super::GG_TILED;
            }
            tabs.push((tab, tid, q));
        }
        let k = routes[0].len();
        // A token's selection: k ids, k weights (and room for a limit), 4 k floats apart.
        let ssel = 4 * k;
        let mut sel = PageVec::<f32>::zeroed((nt * ssel).next_multiple_of(256));
        for (j, route) in routes.iter().enumerate() {
            assert_eq!(route.len(), k);
            for (s, &(e, wt)) in route.iter().enumerate() {
                sel[j * ssel + s] = f32::from_bits(e as u32);
                sel[j * ssel + k + s] = wt;
            }
        }
        let mut xv = PageVec::<f32>::zeroed((nt * h).next_multiple_of(1024));
        xv[..nt * h].copy_from_slice(&x[..nt * h]);
        let act = PageVec::<f32>::zeroed((nt * k * mi).next_multiple_of(1024));
        let y = PageVec::<f32>::zeroed((nt * h).next_multiple_of(1024));
        let (sb, _) = wrap(sel.as_ptr() as *const u8, sel.len() * 4, &mut bufs)?;
        let (xb, _) = wrap(xv.as_ptr() as *const u8, xv.len() * 4, &mut bufs)?;
        let (ab, _) = wrap(act.as_ptr() as *const u8, act.len() * 4, &mut bufs)?;
        let (yb, _) = wrap(y.as_ptr() as *const u8, y.len() * 4, &mut bufs)?;
        let name = |f: MvFmt, part: &str| match tiled {
            Some((r, k)) => format!("mvxt_{}_{r}x{k}_{part}", f.name()),
            None => format!("mvx_{}_{part}", f.name()),
        };
        let (nr, threads) = tiled.map_or((1, 32), |(r, k)| (r, 32 * k));
        let sn = if batched { "bsum" } else { "sum" };
        // (`split`: the split pair kernel, `_pairs`, whatever the GPU.)
        let (pair, pair_threads) = if split {
            let r = pair_rounds(fg, h);
            assert!(tiled.is_none() && r <= 4);
            (self.named_pipeline(&format!("mvx_{}_pairs", fg.name()))?, 32 * r)
        } else {
            (self.named_pipeline(&name(fg, "pair"))?, threads)
        };
        let (sum, sum_nr, sum_threads) = if short {
            assert!(tiled.is_none() && mi == 512 && h.is_multiple_of(8));
            (self.short_sum_pipe(fd, batched)?, 8, 128)
        } else {
            (self.named_pipeline(&name(fd, sn))?, nr, threads)
        };
        // (A geometry of more threads a threadgroup than the device takes of the kernels.)
        if self.max_threads(pair) < pair_threads || self.max_threads(sum) < sum_threads {
            return None;
        }
        let (tg, tu, td) = (&tabs[0], &tabs[if fused { 0 } else { 1 }], tabs.last().unwrap());
        let xbp = [nt as u32, h as u32, ssel as u32, (k * mi) as u32, h as u32, 0, 0, 0];
        let p = |n_out: usize, n_in: usize, mode: MvMode, q: u32, r2: usize| MvParams {
            n_out: n_out as u32,
            n_in: n_in as u32,
            mode: mode as u32,
            rows_per_tg: 1,
            gpr: q,
            ldy: k as u32,
            _p: r2 as u32,
            ..Default::default()
        };
        let res: Vec<Id> = bufs.iter().map(|b| b.id).collect();
        let f = Fns::new(self);
        unsafe {
            let pool = (self.sels.pool_push)();
            let cb = (f.msg0)(self.queue, f.s_cb);
            let enc = (f.enc_type)(cb, f.s_enc_type, 1);
            let e = FastEnc::new(enc, &f);
            e.use_resources(&res);
            let am = if gelu { MvMode::GeluPair } else { MvMode::SiluPair };
            e.pipe(pair);
            e.buf(tg.1, 0, 0);
            e.buf(tu.1, 0, 1);
            e.bytes(&p(mi, h, am, tg.2, if fused { mi } else { 0 }), 4);
            for j in 0..nt {
                e.buf(xb, j * h * 4, 2);
                e.buf(ab, j * k * mi * 4, 3);
                e.buf(sb, j * ssel * 4, 5);
                e.dispatch((mi / nr, k), pair_threads);
            }
            e.barrier();
            e.pipe(sum);
            e.buf(td.1, 0, 0);
            e.buf(td.1, 0, 1);
            e.bytes(&p(h, mi, MvMode::Store, td.2, 0), 4);
            if batched {
                e.buf(ab, 0, 2);
                e.buf(yb, 0, 3);
                e.buf(sb, 0, 5);
                e.bytes(&xbp, 6);
                e.dispatch((nt, h / sum_nr), sum_threads);
            } else {
                for j in 0..nt {
                    e.buf(ab, j * k * mi * 4, 2);
                    e.buf(yb, j * h * 4, 3);
                    e.buf(sb, j * ssel * 4, 5);
                    e.dispatch((h / sum_nr, 1), sum_threads);
                }
            }
            (f.void)(enc, f.s_end);
            (f.void)(cb, f.s_commit);
            (f.void)(cb, f.s_wait);
            (self.sels.pool_pop)(pool);
        }
        let void: MsgVoid = self.o.msg_send();
        for b in &bufs {
            unsafe { void(b.id, self.sels.release) };
        }
        Some((act[..nt * k * mi].to_vec(), y[..nt * h].to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::GgufMatrix;
    use crate::quant::{PageVec, QBuf};

    #[test]
    fn streamed_parts_rollback_unfinished_selections() {
        // Use opaque identifiers. No Metal allocation or release is
        // needed to exercise either failure after partial progress.
        let span = |n: usize| (n, n + 1, std::ptr::without_provenance_mut(n), n as u64);
        let mut layer = PartMap::from([(0, vec![span(1)])]);
        for fail_during_wrap in [true, false] {
            let mut released = Vec::new();
            let result = bind_parts(
                &mut layer,
                &[0, 1, 2],
                true,
                |e, v| {
                    assert_ne!(e, 0);
                    v.push(span(2 * e));
                    if fail_during_wrap && e == 2 {
                        return None;
                    }
                    v.push(span(2 * e + 1));
                    Some(())
                },
                |e, _| (fail_during_wrap || e != 2).then_some(()),
                |id| released.push(id.addr()),
            );
            assert!(result.is_none());
            assert_eq!(layer, PartMap::from([(0, vec![span(1)])]));
            assert_eq!(released, if fail_during_wrap { vec![2, 3, 4] } else { vec![2, 3, 4, 5] });
        }
        // A retry needs only the new buffers in a residency set.
        // Without a set, every selected buffer goes on the encoder.
        let mut run = |resident| {
            bind_parts(
                &mut layer,
                &[0, 1, 2],
                resident,
                |e, v| {
                    v.push(span(e + 1));
                    Some(())
                },
                |_, _| Some(()),
                |_| panic!("no release on success"),
            )
            .unwrap()
            .iter()
            .map(|p| p.addr())
            .collect::<Vec<_>>()
        };
        assert_eq!(run(true), [2, 3]);
        assert!(run(true).is_empty());
        assert_eq!(run(false), [1, 2, 3]);
    }

    /// A value on a boundary between two E2M1 codes for most block scales: an odd number of
    /// quarters of a power of two near `mag`.
    fn x_tie(i: usize, mag: f32) -> f32 {
        let unit = f32::from_bits(mag.to_bits() & 0xff80_0000) / 8.0;
        [1.0f32, 3.0, 5.0, 7.0, 10.0, 14.0, 20.0][i % 7] * unit * if i.is_multiple_of(2) { 1.0 } else { -1.0 }
    }

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    /// One command buffer of `encode` calls; returns the GPU time in seconds.
    fn timed(be: &MetalBackend, encode: impl Fn(&FastEnc)) -> f64 {
        let f = Fns::new(be);
        let time: unsafe extern "C" fn(Id, Sel) -> f64 = be.o.msg_send();
        unsafe {
            let pool = (be.sels.pool_push)();
            let cb = (f.msg0)(be.queue, f.s_cb);
            let enc = if std::env::var_os("OXINFER_MV_CONC").is_some() {
                (f.enc_type)(cb, f.s_enc_type, 1)
            } else {
                (f.msg0)(cb, be.sels.compute_encoder)
            };
            encode(&FastEnc::new(enc, &f));
            (f.void)(enc, f.s_end);
            (f.void)(cb, f.s_commit);
            (f.void)(cb, f.s_wait);
            let g = time(cb, be.o.sel(c"GPUEndTime")) - time(cb, be.o.sel(c"GPUStartTime"));
            (be.sels.pool_pop)(pool);
            g
        }
    }

    /// A random matrix of `fmt`: its bytes, its scale bytes (oxinfer Q8 / Q4) and its values.
    fn matrix(fmt: MvFmt, n_out: usize, n_in: usize, seed: &mut u64) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        matrix_reference(fmt, n_out, n_in, n_out, seed)
    }

    /// Keep the CPU reference to a prefix for large throughput cases.
    fn matrix_reference(fmt: MvFmt, n_out: usize, n_in: usize, rows: usize, seed: &mut u64) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        assert!(rows <= n_out);
        let w16: Vec<u16> = (0..n_out * n_in).map(|_| (lcg(seed).to_bits() >> 16) as u16).collect();
        let mut deq = vec![0f32; rows * n_in];
        let (data, scales) = match fmt {
            MvFmt::Bf16 => {
                deq.iter_mut().zip(&w16).for_each(|(o, &b)| *o = f32::from_bits((b as u32) << 16));
                (w16.iter().flat_map(|v| v.to_le_bytes()).collect(), vec![0u8; 16])
            }
            MvFmt::Q8 => {
                let m = crate::quant::quantize_bf16(&w16, n_out, n_in);
                crate::quant::dequantize_rows(&m, 0, rows, &mut deq);
                (
                    m.q.iter().map(|&v| v as u8).collect(),
                    m.scales.iter().flat_map(|v| v.to_le_bytes()).collect(),
                )
            }
            MvFmt::Q4 => {
                let m = crate::quant::quantize_q4(&w16, n_out, n_in);
                crate::quant::dequantize_rows_q4(&m, 0, rows, &mut deq);
                (m.q.to_vec(), m.scales.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
            // (Its factor is the float the kernels read at the scales' offset.)
            MvFmt::Gguf(GgmlType::NVFP4) => {
                let m = nvfp4_random(n_out, n_in, seed);
                m.dequantize_rows(0, rows, &mut deq);
                let mut sc = m.block_scales.as_ref().unwrap().s[0].to_le_bytes().to_vec();
                sc.resize(16, 0);
                (m.data.to_vec(), sc)
            }
            MvFmt::Gguf(k) => {
                let raw = crate::ggml::random_blocks(k, n_out * n_in / k.block_size(), seed);
                GgufMatrix::from_bytes(k, &raw, n_out, n_in)
                    .unwrap()
                    .dequantize_rows(0, rows, &mut deq);
                (raw, vec![0u8; 16])
            }
        };
        (data, scales, deq)
    }

    /// An NVFP4 matrix as a ModelOpt release's (`crate::model::nvfp4_blocks`): random codes,
    /// E4M3 scales between 2^-3 and 2^3 and a tensor-wide factor that is not a power of two.
    fn nvfp4_random(n_out: usize, n_in: usize, seed: &mut u64) -> GgufMatrix {
        let packed: Vec<u8> = (0..n_out * n_in / 2).map(|_| (lcg(seed).to_bits() >> 9) as u8).collect();
        let sc: Vec<u8> = (0..n_out * n_in / 16).map(|_| 32 + (lcg(seed).to_bits() >> 9) as u8 % 48).collect();
        crate::model::nvfp4_blocks(&packed, &sc, 0.013 + lcg(seed).abs() * 0.01, n_out, n_in).unwrap()
    }

    /// The one-token matvecs of 1, 2 and 4 rows a threadgroup (four SIMD-groups a row, as
    /// [`mv_rows`] picks them) give the same bits, in the store, add and SiLU pair modes, with
    /// rows that leave partial threadgroups and rows of 0.5, 1 and 1.5 chunks a lane.
    #[test]
    fn decode_mv_rows_do_not_change_bits() {
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        let mut seed = 19u64;
        let fmts = [
            MvFmt::Bf16,
            MvFmt::Q8,
            MvFmt::Q4,
            MvFmt::Gguf(GgmlType::MLX8),
            MvFmt::Gguf(GgmlType::F16),
            MvFmt::Gguf(GgmlType::Q4_0),
            MvFmt::Gguf(GgmlType::Q8_0),
            MvFmt::Gguf(GgmlType::Q4_K),
            MvFmt::Gguf(GgmlType::Q5_K),
            MvFmt::Gguf(GgmlType::Q6_K),
            MvFmt::Gguf(GgmlType::IQ4_XS),
        ];
        for fmt in fmts {
            let narrow = (fmt == MvFmt::Gguf(GgmlType::Q8_0)).then_some((37, 2048));
            for (n_out, n_in) in [(37, 4096), (70, 6144)].into_iter().chain(narrow) {
                let (d1, s1, _) = matrix(fmt, n_out, n_in, &mut seed);
                let (d2, s2, _) = matrix(fmt, n_out, n_in, &mut seed);
                let dl = d1.len().next_multiple_of(4096);
                let sl = s1.len().next_multiple_of(4096);
                let mut data = PageVec::<u8>::zeroed(2 * dl);
                let mut sc = PageVec::<u8>::zeroed(2 * sl);
                data[..d1.len()].copy_from_slice(&d1);
                data[dl..dl + d2.len()].copy_from_slice(&d2);
                sc[..s1.len()].copy_from_slice(&s1);
                sc[sl..sl + s2.len()].copy_from_slice(&s2);
                let db = be.wrap(data.as_ptr(), data.len()).unwrap();
                let sb = be.wrap(sc.as_ptr(), sc.len()).unwrap();
                let wt = |i: usize| MvWeight {
                    fmt,
                    n_out,
                    n_in,
                    data: db.id,
                    data_off: (db.offset_bytes + i * dl) as u64,
                    scales: sb.id,
                    scales_off: (sb.offset_bytes + i * sl) as u64,
                    offs: db.id,
                    offs_off: 0,
                    gpr: match fmt {
                        MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                        MvFmt::Bf16 => (n_in * 2) as u32,
                        _ => 0,
                    },
                    gk: 0,
                };
                let x: Vec<f32> = (0..n_in).map(|_| lcg(&mut seed)).collect();
                let y0: Vec<f32> = (0..n_out).map(|_| lcg(&mut seed)).collect();
                let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
                let st = &mut *st;
                assert!(be.ensure_staging(st, n_in * 4, n_out * 4));
                assert_eq!(mv_variant(fmt, n_in).1, 4, "{fmt:?} {n_in}");
                for mode in [MvMode::Store, MvMode::Add, MvMode::SiluPair] {
                    let mut want: Option<Vec<u32>> = None;
                    for nr in [1, 2, 4] {
                        let pipe = be.mv_pipe(fmt, nr, 4).unwrap();
                        unsafe {
                            std::ptr::copy_nonoverlapping(x.as_ptr(), f.contents(st.x) as *mut f32, n_in);
                            std::ptr::copy_nonoverlapping(y0.as_ptr(), f.contents(st.y) as *mut f32, n_out);
                        }
                        let up = wt(1);
                        let pair = (mode == MvMode::SiluPair).then_some(&up);
                        let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| {
                            encode_mv(e, pipe, nr, 4, &wt(0), pair, (st.x, 0), (st.y, 0), mode, (st.x, 0))
                        });
                        assert!(ok);
                        let y = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, n_out) };
                        let bits: Vec<u32> = y.iter().map(|v| v.to_bits()).collect();
                        assert!(bits.iter().all(|&b| f32::from_bits(b).is_finite()), "{fmt:?} {nr} {mode:?}");
                        match &want {
                            None => want = Some(bits),
                            Some(w) => assert!(*w == bits, "{fmt:?} {n_out}x{n_in} {mode:?}: {nr} rows differ from one"),
                        }
                    }
                }
                for b in [db.id, sb.id] {
                    unsafe { (f.void)(b, f.s_release) };
                }
            }
        }
    }

    /// Every matvec kernel variant against an exact (f64) product, in the store, add and SiLU
    /// pair modes, with a row count that leaves a partial threadgroup.
    #[test]
    fn decode_mv_matches_reference() {
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        let (n_out, n_in) = (37, 512);
        let mut seed = 3u64;
        let fmts = [
            MvFmt::Bf16,
            MvFmt::Q8,
            MvFmt::Q4,
            MvFmt::Gguf(GgmlType::F16),
            MvFmt::Gguf(GgmlType::Q4_0),
            MvFmt::Gguf(GgmlType::Q8_0),
            MvFmt::Gguf(GgmlType::Q4_K),
            MvFmt::Gguf(GgmlType::Q5_K),
            MvFmt::Gguf(GgmlType::Q6_K),
            MvFmt::Gguf(GgmlType::Q3_K),
            MvFmt::Gguf(GgmlType::IQ4_XS),
            MvFmt::Gguf(GgmlType::IQ1_S),
            MvFmt::Gguf(GgmlType::IQ1_M),
            MvFmt::Gguf(GgmlType::IQ2_XXS),
            MvFmt::Gguf(GgmlType::NVFP4),
            MvFmt::Gguf(GgmlType::Q4_1),
            MvFmt::Gguf(GgmlType::Q5_0),
            MvFmt::Gguf(GgmlType::Q5_1),
        ];
        for fmt in fmts {
            let (d1, s1, w1) = matrix(fmt, n_out, n_in, &mut seed);
            let (d2, s2, w2) = matrix(fmt, n_out, n_in, &mut seed);
            // Page-aligned copies for wrapping: [d1 | d2] and [s1 | s2].
            let dl = d1.len().next_multiple_of(4096);
            let sl = s1.len().next_multiple_of(4096);
            let mut data = PageVec::<u8>::zeroed(2 * dl);
            let mut sc = PageVec::<u8>::zeroed(2 * sl);
            data[..d1.len()].copy_from_slice(&d1);
            data[dl..dl + d2.len()].copy_from_slice(&d2);
            sc[..s1.len()].copy_from_slice(&s1);
            sc[sl..sl + s2.len()].copy_from_slice(&s2);
            let db = be.wrap(data.as_ptr(), data.len()).unwrap();
            let sb = be.wrap(sc.as_ptr(), sc.len()).unwrap();
            let wt = |i: usize| MvWeight {
                fmt,
                n_out,
                n_in,
                data: db.id,
                data_off: (db.offset_bytes + i * dl) as u64,
                scales: sb.id,
                scales_off: (sb.offset_bytes + i * sl) as u64,
                offs: db.id,
                offs_off: 0,
                gpr: match fmt {
                    MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                    MvFmt::Bf16 => (n_in * 2) as u32,
                    _ => 0,
                },
                gk: 0,
            };
            let x: Vec<f32> = (0..n_in).map(|_| lcg(&mut seed)).collect();
            let y0: Vec<f32> = (0..n_out).map(|_| lcg(&mut seed)).collect();
            let dot = |w: &[f32], r: usize| {
                w[r * n_in..(r + 1) * n_in]
                    .iter()
                    .zip(&x)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>()
            };
            let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
            let st = &mut *st;
            assert!(be.ensure_staging(st, n_in * 4, n_out * 4));
            let variants: Vec<(usize, usize)> = if fmt.specialized() { MV_VARIANTS.to_vec() } else { vec![(2, 4)] };
            for (nr, ks) in variants {
                let pipe = be.mv_pipe(fmt, nr, ks).unwrap();
                for mode in [MvMode::Store, MvMode::Add, MvMode::SiluPair] {
                    unsafe {
                        std::ptr::copy_nonoverlapping(x.as_ptr(), f.contents(st.x) as *mut f32, n_in);
                        std::ptr::copy_nonoverlapping(y0.as_ptr(), f.contents(st.y) as *mut f32, n_out);
                    }
                    let up = wt(1);
                    let pair = (mode == MvMode::SiluPair).then_some(&up);
                    let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                        encode_mv(e, pipe, nr, ks, &wt(0), pair, (st.x, 0), (st.y, 0), mode, (st.x, 0))
                    });
                    assert!(ok);
                    let y = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, n_out) };
                    for r in 0..n_out {
                        let a = dot(&w1, r);
                        let want = match mode {
                            MvMode::Store => a,
                            MvMode::Add => y0[r] as f64 + a,
                            _ => a / (1.0 + (-a).exp()) * dot(&w2, r),
                        };
                        let err = (y[r] as f64 - want).abs() / (want.abs() + 1e-3);
                        assert!(err < 1e-4, "{fmt:?} {nr}x{ks} {mode:?} row {r}: {} vs {want}", y[r]);
                    }
                }
            }
            for b in [db.id, sb.id] {
                unsafe { (f.void)(b, f.s_release) };
            }
        }
    }

    /// A DSpark Markov head's chain on the device (`Backend::markov_greedy`): each slot's
    /// logits plus `w2 * w1[prev]` against an f64 product, `prev` the device's argmax of the slot
    /// before (the host's argmax of the logits it returns).
    #[test]
    fn markov_greedy_matches_host_chain() {
        use crate::gpu::{Backend, MarkovJob};
        let Ok(be) = MetalBackend::new() else { return };
        let mut seed = 11u64;
        let (vocab, rank, k) = (1000usize, 256usize, 5usize);
        let raw = crate::ggml::random_blocks(GgmlType::Q4_K, vocab * rank / GgmlType::Q4_K.block_size(), &mut seed);
        let w2 = GgufMatrix::from_bytes(GgmlType::Q4_K, &raw, vocab, rank).unwrap();
        let mut w2f = vec![0f32; vocab * rank];
        w2.dequantize_rows(0, vocab, &mut w2f);
        let w1: Vec<u16> = (0..vocab * rank).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect();
        let w1_dev = be.upload(&WeightRef::Bf16(&w1), vocab, rank).unwrap();
        let w2_dev = be.upload(&WeightRef::Gguf(&w2), vocab, rank).unwrap();
        let base: Vec<f32> = (0..k * vocab).map(|_| 4.0 * lcg(&mut seed)).collect();
        let (mut logits, mut tokens) = (base.clone(), vec![0u32; k]);
        let first = 17u32;
        assert!(be.markov_greedy(&mut MarkovJob {
            w1: &w1,
            w1_dev: &w1_dev,
            w2: WeightRef::Gguf(&w2),
            w2_dev: &w2_dev,
            rank,
            vocab,
            first,
            logits: &mut logits,
            tokens: &mut tokens,
        }));
        let mut prev = first;
        for i in 0..k {
            let x: Vec<f64> = w1[prev as usize * rank..(prev as usize + 1) * rank]
                .iter()
                .map(|&b| f32::from_bits(u32::from(b) << 16) as f64)
                .collect();
            for j in 0..vocab {
                let (bias, mag) = w2f[j * rank..(j + 1) * rank]
                    .iter()
                    .zip(&x)
                    .fold((0.0, 0.0), |s, (&w, &xv)| (s.0 + w as f64 * xv, s.1 + (w as f64 * xv).abs()));
                let want = base[i * vocab + j] as f64 + bias;
                let got = logits[i * vocab + j] as f64;
                assert!((got - want).abs() <= 1e-5 * (mag + 1.0), "slot {i} row {j}: {got} vs {want}");
            }
            let row = &logits[i * vocab..(i + 1) * vocab];
            assert_eq!(tokens[i], crate::sampler::argmax(row), "slot {i}");
            prev = tokens[i];
        }
    }

    /// The few-rows matvec (`Backend::matvec_rows`) against an exact (f64) product for 1 to 4
    /// rows, plain and SiLU pairs, over short and long rows (every variant `mv_variant` picks)
    /// and a GGUF format on the generic kernel.
    #[test]
    fn matvec_rows_matches_reference() {
        use crate::gpu::{Backend, RowsJob};
        let Ok(be) = MetalBackend::new() else { return };
        let mut seed = 5u64;
        let fmts = [
            GgmlType::Q8_0,
            GgmlType::Q6_K,
            GgmlType::Q4_K,
            GgmlType::F16,
            GgmlType::IQ4_XS,
            GgmlType::NVFP4,
            GgmlType::MLX8,
        ];
        for kind in fmts {
            for (n_out, n_in) in [(37, 512), (70, 2048), (21, 4096), (9, 8192)] {
                let mats: Vec<(GgufMatrix, Vec<f32>)> = (0..2)
                    .map(|_| {
                        let m = if kind == GgmlType::NVFP4 {
                            nvfp4_random(n_out, n_in, &mut seed)
                        } else {
                            let raw = crate::ggml::random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                            GgufMatrix::from_bytes(kind, &raw, n_out, n_in).unwrap()
                        };
                        let mut deq = vec![0f32; n_out * n_in];
                        m.dequantize_rows(0, n_out, &mut deq);
                        (m, deq)
                    })
                    .collect();
                let devs: Vec<_> = mats
                    .iter()
                    .map(|(m, _)| be.upload(&WeightRef::Gguf(m), n_out, n_in).unwrap())
                    .collect();
                for t in 1..=4 {
                    let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut seed)).collect();
                    // The exact product and the sum of the terms' magnitudes (the scale of f32
                    // rounding: random blocks can have large scales that cancel).
                    let dot = |w: &[f32], ti: usize, r: usize| {
                        w[r * n_in..(r + 1) * n_in]
                            .iter()
                            .zip(&x[ti * n_in..(ti + 1) * n_in])
                            .map(|(&a, &b)| (a as f64 * b as f64, (a as f64 * b as f64).abs()))
                            .fold((0.0, 0.0), |s, v| (s.0 + v.0, s.1 + v.1))
                    };
                    let (mut y, mut yp) = (vec![0f32; t * n_out], vec![0f32; t * n_out]);
                    let mut jobs = [
                        RowsJob {
                            w: WeightRef::Gguf(&mats[0].0),
                            dev: &devs[0],
                            up: None,
                            n_out,
                            y: &mut y,
                        },
                        RowsJob {
                            w: WeightRef::Gguf(&mats[0].0),
                            dev: &devs[0],
                            up: Some((WeightRef::Gguf(&mats[1].0), &devs[1])),
                            n_out,
                            y: &mut yp,
                        },
                    ];
                    assert!(be.matvec_rows(&x, t, n_in, &mut jobs), "{kind:?}");
                    for ti in 0..t {
                        for r in 0..n_out {
                            let (a, sa) = dot(&mats[0].1, ti, r);
                            let (u, su) = dot(&mats[1].1, ti, r);
                            let sig = 1.0 / (1.0 + (-a).exp());
                            let p = a * sig * u;
                            // Bounds from the magnitudes (the pair: both factors' errors).
                            let (ea, ep) = (sa, sa * u.abs() + su * (a * sig).abs());
                            for (got, want, scale) in [(y[ti * n_out + r], a, ea), (yp[ti * n_out + r], p, ep)] {
                                let err = (got as f64 - want).abs() / (scale + 1e-3);
                                assert!(
                                    err < 2e-6,
                                    "{kind:?} {n_out}x{n_in} t {t} token {ti} row {r}: {got} vs {want} ({err:e})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Qwen4's expert down projections, including routes shared by some rows. The
    /// half SIMD-groups must give the old 32-lane sums bit for bit.
    #[test]
    fn decode_short_expert_sums() {
        let Ok(be) = MetalBackend::new() else { return };
        if super::super::guard::cap().is_some_and(|c| c < 128) {
            return;
        }
        let (h, mi, ne, nt) = (256, 512, 10, 3);
        let mut seed = 1827;
        let x: Vec<_> = (0..nt * h).map(|_| lcg(&mut seed)).collect();
        let routes: Vec<Vec<_>> = (0..nt)
            .map(|t| (0..8).map(|i| ((i + 3 * t) % ne, (i + 1) as f32 / 36.)).collect())
            .collect();
        let rr: Vec<_> = routes.iter().map(Vec::as_slice).collect();
        for fmt in all_formats().filter(|f| short_sum_format(*f)) {
            let MvFmt::Gguf(kind) = fmt else { unreachable!() };
            let mut weights = |rows, cols| {
                (0..ne)
                    .map(|_| {
                        let bytes = crate::ggml::random_blocks(kind, rows * cols / kind.block_size(), &mut seed);
                        GgufMatrix::from_bytes(kind, &bytes, rows, cols).unwrap()
                    })
                    .collect::<Vec<_>>()
            };
            let (gate, down) = (weights(2 * mi, h), weights(h, mi));
            let gate: Vec<_> = gate.iter().map(WeightRef::Gguf).collect();
            let down: Vec<_> = down.iter().map(WeightRef::Gguf).collect();
            for batched in [false, true] {
                let run = |short| {
                    be.decode_experts_rows(&gate, None, &down, (h, mi), false, &x, &rr, None, batched, short, false)
                        .unwrap()
                        .1
                };
                for (i, (a, b)) in run(false).iter().zip(run(true)).enumerate() {
                    assert!(
                        a.is_finite() && a.to_bits() == b.to_bits(),
                        "{kind:?} batched={batched} at {i}: {a} vs {b}"
                    );
                }
            }
        }
    }

    /// The split gate / up pair kernel (`mvx_<fmt>_pairs`) gives `mvx_<fmt>_pair`'s activations
    /// bit for bit, for every GGUF format of the expert kernels, rows of 2 to 4 rounds of chunks
    /// (and a short last round), fused and separate gate / up tensors, SiLU and GELU.
    #[test]
    fn decode_split_expert_pairs() {
        let Ok(be) = MetalBackend::new() else { return };
        if super::super::guard::cap().is_some_and(|c| c < 128) {
            return;
        }
        let (mi, ne, nt) = (256, 6, 2);
        let mut seed = 4211;
        for fmt in all_formats() {
            let MvFmt::Gguf(kind) = fmt else { continue };
            for h in [2048usize, 2816, 4096] {
                if !h.is_multiple_of(kind.block_size()) || !(2..=4).contains(&pair_rounds(fmt, h)) {
                    continue;
                }
                let x: Vec<_> = (0..nt * h).map(|_| lcg(&mut seed)).collect();
                let routes: Vec<Vec<_>> = (0..nt)
                    .map(|t| (0..4).map(|i| ((i + 2 * t) % ne, (i + 1) as f32 / 10.)).collect())
                    .collect();
                let rr: Vec<_> = routes.iter().map(Vec::as_slice).collect();
                let mut weights = |rows, cols| {
                    (0..ne)
                        .map(|_| {
                            let bytes = crate::ggml::random_blocks(kind, rows * cols / kind.block_size(), &mut seed);
                            GgufMatrix::from_bytes(kind, &bytes, rows, cols).unwrap()
                        })
                        .collect::<Vec<_>>()
                };
                let (gate, up, down) = (weights(2 * mi, h), weights(mi, h), weights(h, mi));
                let gate: Vec<_> = gate.iter().map(WeightRef::Gguf).collect();
                let up: Vec<_> = up.iter().map(WeightRef::Gguf).collect();
                let down: Vec<_> = down.iter().map(WeightRef::Gguf).collect();
                for (fused, gelu) in [(true, false), (false, false), (true, true)] {
                    let u = (!fused).then_some(&up[..]);
                    let g = if fused { &gate[..] } else { &gate[..ne] };
                    let run = |split| {
                        be.decode_experts_rows(g, u, &down, (h, mi), gelu, &x, &rr, None, false, false, split)
                            .unwrap()
                    };
                    let (a, b) = (run(false), run(true));
                    for (i, (p, q)) in a.0.iter().zip(&b.0).chain(a.1.iter().zip(&b.1)).enumerate() {
                        assert!(
                            p.is_finite() && p.to_bits() == q.to_bits(),
                            "{kind:?} h {h} fused {fused} gelu {gelu} at {i}: {p} vs {q}"
                        );
                    }
                }
            }
        }
    }

    /// The multi-token matvecs give every token's rows bit for bit as the single-token kernel does
    /// (speculative verification on the GPU reproduces one-token decoding), in every mode, for
    /// every format of the decode kernels (oxinfer Q4 with and without MLX's affine offsets), and
    /// for rows short and long enough that each lane takes one or several chunks.
    #[test]
    fn decode_mvk_matches_single_token() {
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        eprintln!("[f32 SIMD-group multiply-accumulates are fused chains: {}]", mma_chains(&be));
        let mut seed = 5u64;
        // (format, affine offset groups of 32-value blocks: 0 none)
        let mut fmts: Vec<(MvFmt, u32)> = all_formats().map(|f| (f, 0)).collect();
        fmts.push((MvFmt::Q4, 2));
        fmts.push((MvFmt::Q4, 1));
        // (An offset per 256 values: the INT4 folder's.)
        fmts.push((MvFmt::Q4, 8));
        fmts.push((MvFmt::Gguf(GgmlType::NVFP4), 0));
        let shapes: &[(usize, usize, &[usize])] = &[
            (37, 512, &[2, 5, 8, 11]),
            (19, 4096, &[3, 8]),
            (13, 1536, &[4, 16]),
            (11, 3072, &[6, 7]),
            (5, 12288, &[2, 8]),
            (29, 256, &[2, 3]),
        ];
        // Mistral 5 Nano's BF16 projections. Include a last partial row group.
        let bf16: &[(usize, usize, &[usize])] = &[(3073, 4096, &[2, 3, 4, 5, 6, 7, 8]), (4097, 3072, &[2, 4, 6, 8, 11])];
        // Glimmer's row lengths, enough rows to take the larger threadgroups. Leave
        // a last partial group in both cases.
        let glimmer: &[(usize, usize, &[usize])] = &[(1025, 6656, &[2, 3, 4, 5, 6, 7, 8, 11]), (1025, 19968, &[2, 4, 8, 16])];
        // At ks=4 compare Qwen4's two-group batched kernel with four groups for one token.
        // With the shapes of `mvk_rows_m3`'s batched-rows choices (M3-class GPUs; elsewhere
        // the table's).
        let qwen: &[(usize, usize, &[usize])] = &[
            (4097, 2048, &[2, 3, 4, 5, 6, 7, 8, 9, 16]),
            (256, 8192, &[9, 13, 16]),
            (512, 2048, &[9, 12, 16]),
            (2049, 2048, &[6, 8]),
            (2049, 4096, &[6, 8]),
            (257, 8192, &[2, 8]),
            (5, 8192, &[4, 8]),
            (2049, 512, &[2, 4, 5, 8]),
        ];
        // GSQ-RCO's dense projections and the Q5_K head. Exercise
        // odd batch sizes and a last partial threadgroup.
        let gsq: &[(usize, usize, &[usize])] = &[
            (2049, 4096, &[2, 4, 5, 6, 7, 8, 9, 16]),
            (4097, 2048, &[2, 4, 5, 7, 8, 13]),
            (MVK_TALL + 1, 2048, &[2, 3, 4, 8, 9, 16]),
        ];
        let q4k: &[(usize, usize, &[usize])] = &[
            (1025, 4096, &[2, 3, 8]),
            (2049, 4096, &[2, 4, 5]),
            (4097, 4096, &[2, 3, 5, 6, 8]),
            (1025, 12288, &[2]),
            // Muse Glimmer's rows of several chunks a lane (`mvk_rows_m3`).
            (4097, 6656, &[2, 4, 6, 8]),
            (1025, 19968, &[3, 8]),
        ];
        // Muse Glimmer's rows of the INT4 folder (`mvk_rows_m3`'s packed blocks at 2 and 3 tokens).
        let q4: &[(usize, usize, &[usize])] = &[(1025, 6656, &[2, 3, 4]), (1025, 4096, &[2, 3])];
        let q6k: &[(usize, usize, &[usize])] = &[
            (1025, 4096, &[2, 5]),
            (2049, 4096, &[2]),
            (1025, 12288, &[2]),
            (MVK_TALL + 1, 4096, &[2, 4, 6]),
        ];
        for &(fmt, gk) in &fmts {
            let more = match fmt {
                MvFmt::Bf16 => bf16,
                MvFmt::Gguf(GgmlType::NVFP4) => glimmer,
                MvFmt::Gguf(GgmlType::Q8_0) => qwen,
                MvFmt::Gguf(GgmlType::Q5_K) => gsq,
                MvFmt::Gguf(GgmlType::IQ4_XS) => &gsq[..2],
                MvFmt::Gguf(GgmlType::Q4_K) => q4k,
                MvFmt::Gguf(GgmlType::Q6_K) => q6k,
                MvFmt::Q4 => q4,
                _ => &[],
            };
            for &(n_out, n_in, toks) in shapes.iter().chain(more) {
                let (d1, s1, _) = matrix(fmt, n_out, n_in, &mut seed);
                let (d2, s2, _) = matrix(fmt, n_out, n_in, &mut seed);
                // Exercise two-byte BF16 and byte-aligned NVFP4 slices.
                // Keep the second matrix page-aligned.
                let start = match fmt {
                    MvFmt::Bf16 => 2,
                    MvFmt::Gguf(GgmlType::NVFP4) => 1,
                    _ => 0,
                };
                let dl = (start + d1.len()).next_multiple_of(4096);
                let sl = s1.len().next_multiple_of(4096);
                // Affine offsets: bf16 values per (row, group), as MLX stores them.
                let gpr_aff = if gk != 0 { n_in / 32 / gk as usize } else { 0 };
                let ol = (n_out * gpr_aff * 2).next_multiple_of(4096).max(4096);
                let mut data = PageVec::<u8>::zeroed(2 * dl);
                let mut sc = PageVec::<u8>::zeroed(2 * sl);
                let mut ob = PageVec::<u8>::zeroed(2 * ol);
                data[start..start + d1.len()].copy_from_slice(&d1);
                data[dl..dl + d2.len()].copy_from_slice(&d2);
                sc[..s1.len()].copy_from_slice(&s1);
                sc[sl..sl + s2.len()].copy_from_slice(&s2);
                for i in 0..2 * n_out * gpr_aff {
                    let v = (lcg(&mut seed) * 0.3).to_bits() >> 16;
                    let at = (i / (n_out * gpr_aff)) * ol + (i % (n_out * gpr_aff)) * 2;
                    ob[at..at + 2].copy_from_slice(&(v as u16).to_le_bytes());
                }
                let db = be.wrap(data.as_ptr(), data.len()).unwrap();
                let sb = be.wrap(sc.as_ptr(), sc.len()).unwrap();
                let obb = be.wrap(ob.as_ptr(), ob.len()).unwrap();
                let wt = |i: usize| MvWeight {
                    fmt,
                    n_out,
                    n_in,
                    data: db.id,
                    data_off: (db.offset_bytes + if i == 0 { start } else { dl }) as u64,
                    scales: sb.id,
                    scales_off: (sb.offset_bytes + i * sl) as u64,
                    offs: obb.id,
                    offs_off: (obb.offset_bytes + i * ol) as u64,
                    gpr: match fmt {
                        MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                        MvFmt::Bf16 => (n_in * 2) as u32,
                        _ => gpr_aff as u32,
                    },
                    gk,
                };
                let ntok_max = *toks.iter().max().unwrap();
                // Token rows of x n_in + 16 floats apart, of y n_out + 3 (gates: one per token, at y's end).
                let (sx, sy) = (n_in + 16, n_out + 3);
                let x: Vec<f32> = (0..ntok_max * sx).map(|_| lcg(&mut seed) * 4.0).collect();
                let y0: Vec<f32> = (0..ntok_max * sy).map(|_| lcg(&mut seed)).collect();
                let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
                let st = &mut *st;
                assert!(be.ensure_staging(st, ntok_max * sx * 4, ntok_max * sy * 4));
                let ks_list: Vec<usize> = if fmt.specialized() { vec![1, 2, 4] } else { vec![4] };
                for &ntok in toks {
                    for &ks in &ks_list {
                        let nr = if fmt.specialized() { 1 } else { 2 };
                        for mode in [
                            MvMode::Store,
                            MvMode::Add,
                            MvMode::SiluPair,
                            MvMode::GeluPair,
                            MvMode::AddGated,
                            MvMode::SqTanhClamp,
                            MvMode::SiluClampPair,
                        ] {
                            let up = wt(1);
                            let pair = matches!(mode, MvMode::SiluPair | MvMode::GeluPair | MvMode::SiluClampPair).then_some(&up);
                            let reset = || unsafe {
                                std::ptr::copy_nonoverlapping(x.as_ptr(), f.contents(st.x) as *mut f32, x.len());
                                std::ptr::copy_nonoverlapping(y0.as_ptr(), f.contents(st.y) as *mut f32, y0.len());
                            };
                            reset();
                            let pipe = be.mv_pipe(fmt, nr, ks).unwrap();
                            let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                                for j in 0..ntok {
                                    encode_mv(
                                        e,
                                        pipe,
                                        nr,
                                        ks,
                                        &wt(0),
                                        pair,
                                        (st.x, j * sx * 4),
                                        (st.y, j * sy * 4),
                                        mode,
                                        (st.y, (j * sy + n_out) * 4),
                                    );
                                }
                            });
                            assert!(ok);
                            let want: Vec<f32> = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, y0.len()) }.to_vec();
                            // The short-row kernel (`mv_short`) gives the one-row kernel's bits.
                            if let Some((snr, sks)) = mv_short(fmt, n_in).filter(|_| ks == 1 && gk == 0) {
                                reset();
                                let spipe = be.mv_pipe(fmt, snr, sks).unwrap();
                                let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                                    for j in 0..ntok {
                                        encode_mv(
                                            e,
                                            spipe,
                                            snr,
                                            sks,
                                            &wt(0),
                                            pair,
                                            (st.x, j * sx * 4),
                                            (st.y, j * sy * 4),
                                            mode,
                                            (st.y, (j * sy + n_out) * 4),
                                        );
                                    }
                                });
                                assert!(ok);
                                let got = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, y0.len()) };
                                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "{fmt:?} [{n_out}, {n_in}] short rows {mode:?} at {i}: {a} vs {b}"
                                    );
                                }
                            }
                            // `OXINFER_MV_DUMP=file`: the one-token results appended to `file`
                            // (compare builds: one-token decoding must not change).
                            if let Some(path) = std::env::var_os("OXINFER_MV_DUMP") {
                                use std::io::Write as _;
                                let mut o = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
                                o.write_all(&want.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
                                    .unwrap();
                                continue;
                            }
                            reset();
                            // Take the same kernel as a plan for this many tokens.
                            let pipes = be.mvk_pipes(fmt, n_out, n_in, ks, ntok, pair.is_some()).unwrap();
                            let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                                encode_mvk_plan(
                                    e,
                                    &pipes,
                                    &wt(0),
                                    pair,
                                    mode,
                                    ntok,
                                    (st.x, 0),
                                    (st.y, 0),
                                    (st.y, n_out * 4),
                                    (sx, sy, sy),
                                );
                            });
                            assert!(ok);
                            let got = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, y0.len()) };
                            for j in 0..ntok {
                                for r in 0..n_out {
                                    let (a, b) = (got[j * sy + r], want[j * sy + r]);
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "{fmt:?} gk {gk} [{n_out}, {n_in}] {ntok} tokens ks {ks} {mode:?} token {j} row {r}: {a} vs {b}"
                                    );
                                }
                            }
                        }
                    }
                }
                for b in [db.id, sb.id, obb.id] {
                    unsafe { (f.void)(b, f.s_release) };
                }
            }
        }
    }

    #[test]
    fn matrix_and_sweep_kernels_share_equivalent_token_counts() {
        let fmt = MvFmt::Gguf(GgmlType::Q4_K);
        let src = format_kernels_src(fmt.name()).unwrap();
        let matrix = |tt| fmt.mvk_name(8, 4, tt, MvkKind::Mma, MVK_MMA_GEO);
        let sweep = |tt| fmt.mvk_name(2, 4, tt, MvkKind::Sweeps, MvkGeo::ONE);
        for tt in MVK_CLASSES {
            let mma = matrix(tt);
            assert_eq!(mma, matrix(if tt > 8 { 16 } else { 8 }));
            assert_eq!(src.matches(&format!("({mma},")).count(), 1);
            assert_eq!(sweep(tt), sweep(16));
            assert_eq!(MvkKind::Float.kernel_tokens(tt), tt);
        }
        assert_ne!(matrix(8), matrix(16));
    }

    /// The SIMD-group matrix kernels ([`MvkKind::Mma`]) of BF16, NVFP4, Q8_0, IQ4_XS, Q4_K, Q6_K and oxinfer Q4 (with no
    /// offsets, an offset per block of 32 and one per 256 values, the INT4 folder's) against the
    /// one-token kernel, bit for bit: every mode, 1 to 16 tokens, 1, 2 and 4 SIMD-groups a row
    /// (NVFP4: 4, its only one-token split), Muse Glimmer's row lengths and a last partial
    /// threadgroup. Where [`mma_chains`] does not hold, no plan takes the kernels: nothing to
    /// compare.
    #[test]
    fn decode_mma_matches_single_token() {
        let Ok(be) = MetalBackend::new() else { return };
        if !mma_chains(&be) {
            eprintln!("[no exact SIMD-group matrix kernels on this device]");
            return;
        }
        let f = Fns::new(&be);
        let mut seed = 77u64;
        let fmts = [
            (MvFmt::Gguf(GgmlType::Q8_0), 0u32),
            (MvFmt::Gguf(GgmlType::Q4_K), 0),
            (MvFmt::Gguf(GgmlType::Q6_K), 0),
            (MvFmt::Gguf(GgmlType::IQ4_XS), 0),
            (MvFmt::Q4, 0),
            (MvFmt::Q4, 1),
            (MvFmt::Q4, 8),
            (MvFmt::Gguf(GgmlType::NVFP4), 0),
            (MvFmt::Bf16, 0),
        ];
        let shapes = [(1029usize, 6656usize), (1027, 19968), (1031, 4096), (263, 6656)];
        const T: usize = 16;
        let mut checked = 0usize;
        for &(fmt, gk) in &fmts {
            // Odd numbers of blocks end in a partial group of lanes.
            let tail = match fmt {
                MvFmt::Bf16 => Some((33, 2064)),
                MvFmt::Gguf(GgmlType::NVFP4) => Some((33, 2112)),
                MvFmt::Gguf(GgmlType::Q6_K) => Some((33, 2304)),
                _ => None,
            };
            for (n_out, n_in) in shapes.into_iter().chain(tail) {
                let (d1, s1, _) = matrix(fmt, n_out, n_in, &mut seed);
                let (d2, s2, _) = matrix(fmt, n_out, n_in, &mut seed);
                let dl = d1.len().next_multiple_of(4096);
                let sl = s1.len().next_multiple_of(4096);
                let gpr_aff = if gk != 0 { n_in / 32 / gk as usize } else { 0 };
                let ol = (n_out * gpr_aff * 2).next_multiple_of(4096).max(4096);
                let mut data = PageVec::<u8>::zeroed(2 * dl);
                let mut sc = PageVec::<u8>::zeroed(2 * sl);
                let mut ob = PageVec::<u8>::zeroed(2 * ol);
                data[..d1.len()].copy_from_slice(&d1);
                data[dl..dl + d2.len()].copy_from_slice(&d2);
                sc[..s1.len()].copy_from_slice(&s1);
                sc[sl..sl + s2.len()].copy_from_slice(&s2);
                for i in 0..2 * n_out * gpr_aff {
                    let v = (lcg(&mut seed) * 0.3).to_bits() >> 16;
                    let at = (i / (n_out * gpr_aff)) * ol + (i % (n_out * gpr_aff)) * 2;
                    ob[at..at + 2].copy_from_slice(&(v as u16).to_le_bytes());
                }
                let db = be.wrap(data.as_ptr(), data.len()).unwrap();
                let sb = be.wrap(sc.as_ptr(), sc.len()).unwrap();
                let obb = be.wrap(ob.as_ptr(), ob.len()).unwrap();
                let wt = |i: usize| MvWeight {
                    fmt,
                    n_out,
                    n_in,
                    data: db.id,
                    data_off: (db.offset_bytes + i * dl) as u64,
                    scales: sb.id,
                    scales_off: (sb.offset_bytes + i * sl) as u64,
                    offs: obb.id,
                    offs_off: (obb.offset_bytes + i * ol) as u64,
                    gpr: match fmt {
                        MvFmt::Bf16 => (2 * n_in) as u32,
                        MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                        _ => gpr_aff as u32,
                    },
                    gk,
                };
                // Token rows of x n_in + 16 floats apart, of y n_out + 3 (gates at y's end).
                let (sx, sy) = (n_in + 16, n_out + 3);
                let x: Vec<f32> = (0..T * sx).map(|_| lcg(&mut seed) * 4.0).collect();
                let y0: Vec<f32> = (0..T * sy).map(|_| lcg(&mut seed)).collect();
                let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
                let st = &mut *st;
                assert!(be.ensure_staging(st, T * sx * 4, T * sy * 4));
                let reset = || unsafe {
                    std::ptr::copy_nonoverlapping(x.as_ptr(), f.contents(st.x) as *mut f32, x.len());
                    std::ptr::copy_nonoverlapping(y0.as_ptr(), f.contents(st.y) as *mut f32, y0.len());
                };
                let ks_list: &[usize] = if fmt.specialized() { &[1, 2, 4] } else { &[4] };
                for &ks in ks_list {
                    let nr = if fmt.specialized() { 1 } else { 2 };
                    for mode in [
                        MvMode::Store,
                        MvMode::Add,
                        MvMode::SiluPair,
                        MvMode::GeluPair,
                        MvMode::AddGated,
                        MvMode::SqTanhClamp,
                        MvMode::SiluClampPair,
                    ] {
                        let up = wt(1);
                        let pair = matches!(mode, MvMode::SiluPair | MvMode::GeluPair | MvMode::SiluClampPair).then_some(&up);
                        reset();
                        let pipe = be.mv_pipe(fmt, nr, ks).unwrap();
                        let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| {
                            for j in 0..T {
                                encode_mv(
                                    e,
                                    pipe,
                                    nr,
                                    ks,
                                    &wt(0),
                                    pair,
                                    (st.x, j * sx * 4),
                                    (st.y, j * sy * 4),
                                    mode,
                                    (st.y, (j * sy + n_out) * 4),
                                );
                            }
                        });
                        assert!(ok);
                        let want: Vec<f32> = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, y0.len()) }.to_vec();
                        for (ntok, geo) in (1..=T).flat_map(|t| [MVK_MMA_GEO, MVK_MMA_MID, MVK_MMA_FEW].map(|g| (t, g))) {
                            reset();
                            let tt = MVK_CLASSES[mvk_class(ntok)];
                            // (The lanes' batches over more SIMD-groups: the same sums.)
                            let mp = be.mvk_pipe(fmt, 8, ks, tt, MvkKind::Mma, geo).unwrap();
                            let threads = 32 * ks * (1 + pair.is_some() as usize) * geo.g;
                            // A constrained device may support only the smaller
                            // matrix geometries. Exercise the planner's exact
                            // alternative in place of an illegal dispatch.
                            let pick = if be.max_threads(mp) >= threads {
                                (mp, 8, threads)
                            } else {
                                let planned = be.mvk_pipes(fmt, n_out, n_in, ks, ntok, pair.is_some()).unwrap().pick(ntok);
                                assert!(planned.2 <= be.max_threads(planned.0));
                                planned
                            };
                            let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| {
                                encode_mvk(e, pick, &wt(0), pair, mode, ntok, (st.x, 0), (st.y, 0), (st.y, n_out * 4), sx, sy);
                            });
                            assert!(ok);
                            let got = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, y0.len()) };
                            for j in 0..T {
                                for r in 0..n_out {
                                    let (a, b) = (got[j * sy + r], if j < ntok { want[j * sy + r] } else { y0[j * sy + r] });
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "{fmt:?} gk {gk} [{n_out}, {n_in}] {ntok} tokens ks {ks} {geo:?} {mode:?} token {j} row {r}: {a} vs {b}"
                                    );
                                }
                            }
                            checked += ntok * n_out;
                        }
                    }
                }
                for b in [db.id, sb.id, obb.id] {
                    unsafe { (f.void)(b, f.s_release) };
                }
            }
        }
        eprintln!("[{checked} rows of the SIMD-group matrix kernels, each its one-token bits]");
    }

    /// `mvh_*` (`dec_hc_up`) against the three ops it replaces (`dec_ew` SiLU of the down
    /// projection, the up projection's short-row matvec, `dec_ew` hyper-connection read), within
    /// 1e-6 of the largest output, for each stream count and the formats it is made for.
    #[test]
    fn decode_hc_up_matches_three_ops() {
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        let ew = be.named_pipeline("dec_ew").unwrap();
        let mut seed = 21u64;
        for fmt in all_formats().filter(|f| f.mvh()) {
            for hc in [2usize, 4, 8] {
                let n_in = 32 / hc * fmt.chunk();
                if let MvFmt::Gguf(k) = fmt
                    && !n_in.is_multiple_of(k.block_size())
                {
                    continue;
                }
                let n = 40;
                let n_out = hc * n;
                let (d, sc, _) = matrix(fmt, n_out, n_in, &mut seed);
                let mut data = PageVec::<u8>::zeroed(d.len().next_multiple_of(4096));
                let mut scl = PageVec::<u8>::zeroed(sc.len().next_multiple_of(4096));
                data[..d.len()].copy_from_slice(&d);
                scl[..sc.len()].copy_from_slice(&sc);
                let db = be.wrap(data.as_ptr(), data.len()).unwrap();
                let sb = be.wrap(scl.as_ptr(), scl.len()).unwrap();
                let w = MvWeight {
                    fmt,
                    n_out,
                    n_in,
                    data: db.id,
                    data_off: db.offset_bytes as u64,
                    scales: sb.id,
                    scales_off: sb.offset_bytes as u64,
                    offs: db.id,
                    offs_off: 0,
                    gpr: match fmt {
                        MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                        MvFmt::Bf16 => (n_in * 2) as u32,
                        _ => 0,
                    },
                    gk: 0,
                };
                // x: lo (n_in) at 0, xn (n_out) at 1024 floats; y: the gate (n_out) at 0, the
                // three ops' output (n) at 4096 floats, the fused kernel's at 8192.
                let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
                let st = &mut *st;
                assert!(be.ensure_staging(st, 4096 * 4, 12288 * 4));
                let lo: Vec<f32> = (0..n_in).map(|_| lcg(&mut seed) * 6.0).collect();
                let xn: Vec<f32> = (0..n_out).map(|_| lcg(&mut seed) * 2.0).collect();
                unsafe {
                    let xp = f.contents(st.x) as *mut f32;
                    std::ptr::copy_nonoverlapping(lo.as_ptr(), xp, n_in);
                    std::ptr::copy_nonoverlapping(xn.as_ptr(), xp.add(1024), n_out);
                }
                let (snr, sks) = mv_short(fmt, n_in).unwrap();
                let spipe = be.mv_pipe(fmt, snr, sks).unwrap();
                let hpipe = be.named_pipeline(&format!("mvh_{}_{}", fmt.name(), 32 / hc)).unwrap();
                let sc = 1.0 / hc as f32;
                let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                    // The fused kernel first (it reads lo before the SiLU below rewrites it).
                    encode_mv(
                        e,
                        hpipe,
                        4 * hc,
                        4,
                        &w,
                        None,
                        (st.x, 0),
                        (st.y, 8192 * 4),
                        MvMode::Store,
                        (st.x, 1024 * 4),
                    );
                    e.barrier();
                    e.pipe(ew);
                    e.buf(st.x, 0, 0);
                    e.buf(st.x, 0, 1);
                    e.buf(st.x, 0, 2);
                    e.bytes(&[3.0f32, sc, 0.0, 0.0], 3);
                    e.bytes(&(n_in as u32), 4);
                    e.dispatch_flat(n_in, 1, 256);
                    e.barrier();
                    encode_mv(e, spipe, snr, sks, &w, None, (st.x, 0), (st.y, 0), MvMode::Store, (st.y, 0));
                    e.barrier();
                    e.pipe(ew);
                    e.buf(st.y, 0, 0);
                    e.buf(st.x, 1024 * 4, 1);
                    e.buf(st.y, 4096 * 4, 2);
                    e.bytes(&[4.0f32, hc as f32, 0.0, sc], 3);
                    e.bytes(&(n as u32), 4);
                    e.dispatch_flat(n, 1, 256);
                });
                assert!(ok);
                let y = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, 12288) };
                let m = (0..n).fold(0f32, |m, i| m.max(y[4096 + i].abs()));
                for i in 0..n {
                    let (a, b) = (y[8192 + i], y[4096 + i]);
                    assert!((a - b).abs() <= 1e-6 * m, "{fmt:?} hc {hc} output {i}: {a} vs {b} (largest {m})");
                }
                if fmt == MvFmt::Gguf(GgmlType::Q8_0) && hc == 4 && mma_chains(&be) {
                    // Every column of a full or partial tile must match
                    // the fused one-token kernel, including the second
                    // tile and the gaps between rows.
                    let mp = be.named_pipeline("mvh_Q8_0_8m").unwrap();
                    const T: usize = 16;
                    let (sx, sg, sy) = (n_in + 32, n_out + 8, n + 8);
                    let input: Vec<_> = (0..T * (sx + sg)).map(|_| lcg(&mut seed) * 6.0).collect();
                    assert!(be.ensure_staging(st, input.len() * 4, 2 * T * sy * 4));
                    unsafe {
                        std::ptr::copy_nonoverlapping(input.as_ptr(), f.contents(st.x) as *mut f32, input.len());
                    }
                    for t in 1..=T {
                        unsafe {
                            std::ptr::write_bytes(f.contents(st.y) as *mut u32, 0, 2 * T * sy);
                        }
                        let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| {
                            for j in 0..t {
                                encode_mv(
                                    e,
                                    hpipe,
                                    16,
                                    4,
                                    &w,
                                    None,
                                    (st.x, j * sx * 4),
                                    (st.y, j * sy * 4),
                                    MvMode::Store,
                                    (st.x, (T * sx + j * sg) * 4),
                                );
                            }
                            encode_mvk_t(
                                e,
                                (mp, 32, 128),
                                &w,
                                None,
                                MvMode::Store,
                                t,
                                (st.x, 0),
                                (st.y, T * sy * 4),
                                (st.x, T * sx * 4),
                                (sx, sy, sg),
                            );
                        });
                        assert!(ok);
                        let y = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const u32, 2 * T * sy) };
                        let (want, got) = y.split_at(T * sy);
                        for (i, (a, b)) in want.iter().zip(got).enumerate() {
                            assert_eq!(a, b, "{t} tokens, output {i}");
                        }
                    }
                }
                for b in [db.id, sb.id] {
                    unsafe { (f.void)(b, f.s_release) };
                }
            }
        }
    }

    /// `dec_nvfp4_act` and `dec_nvfp4_act_t` against [`crate::glimmer::nvfp4_act`], bit for
    /// bit: rows of several magnitudes with values on the codes' boundaries, zeros, NaNs and
    /// infinities, for activation scales that make large and tiny block scales.
    #[test]
    fn dec_nvfp4_act_is_the_definition() {
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        let (one, many) = (
            be.named_pipeline("dec_nvfp4_act").expect("dec_nvfp4_act"),
            be.named_pipeline("dec_nvfp4_act_t").expect("dec_nvfp4_act_t"),
        );
        let (t, stride) = (3usize, 1040usize);
        let mut seed = 5u64;
        let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
        let st = &mut *st;
        assert!(be.ensure_staging(st, t * stride * 4, 2 * t * stride * 4));
        for (case, act_scale) in [0.0015f32, 0.004, 0.07, 1.0, 3.0e-5, 40.0].into_iter().enumerate() {
            // Alternate whole SIMD-groups with a final half-group.
            let n = 1024 - 16 * (case % 2);
            let mut x = vec![0f32; t * stride];
            for (i, v) in x.iter_mut().enumerate() {
                let mag = [0.01f32, 0.3, 2.0, 30.0, 1e-4, 400.0][(i / 48 + case) % 6];
                *v = lcg(&mut seed) * mag;
                // Exact multiples of a quarter of the block's first value: ties of the codes.
                match i % 37 {
                    5 => *v = 0.0,
                    9 => *v = -0.0,
                    11 => *v = x_tie(i, mag),
                    _ => {}
                }
            }
            if case == 1 {
                // One half of the group returns early for a zero scale.
                x[16..32].fill(0.0);
                x[stride + 32..stride + 48].fill(0.0);
                (x[70], x[200], x[333], x[stride + 9]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
            }
            let mut want = x.clone();
            for row in want.chunks_mut(stride) {
                crate::glimmer::nvfp4_act(&mut row[..n], n, act_scale);
            }
            unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), f.contents(st.x) as *mut f32, x.len()) };
            let p = [1.0f32 / act_scale, 0.0, 0.0, 0.0];
            let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                // One row, then the three rows at their stride.
                e.pipe(one);
                e.buf(st.x, 0, 0);
                e.buf(st.x, 0, 1);
                e.buf(st.y, 0, 2);
                e.bytes(&p, 3);
                e.bytes(&(n as u32), 4);
                e.dispatch_flat(n, 1, 256);
                e.pipe(many);
                e.buf(st.x, 0, 0);
                e.buf(st.x, 0, 1);
                e.buf(st.y, t * stride * 4, 2);
                e.bytes(&p, 3);
                e.bytes(&(n as u32), 4);
                e.bytes(&[stride as u32, stride as u32, stride as u32, 0], 5);
                e.dispatch_flat(n, t, 256);
            });
            assert!(ok);
            let y = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, 2 * t * stride) };
            let mut codes = std::collections::BTreeSet::new();
            for r in 0..t {
                for i in 0..n {
                    let w = want[r * stride + i];
                    let got = y[t * stride + r * stride + i];
                    assert_eq!(
                        got.to_bits(),
                        w.to_bits(),
                        "scale {act_scale}, row {r}, value {i}: {} gives {got} on the device, {w} on the CPU",
                        x[r * stride + i]
                    );
                    if r == 0 {
                        assert_eq!(y[i].to_bits(), w.to_bits(), "scale {act_scale}, one row, value {i}");
                    }
                    codes.insert(w.to_bits());
                }
            }
            assert!(codes.len() > 8, "scale {act_scale}: {} distinct values only", codes.len());
        }
    }

    /// The greedy chain's kernels against the host: `dec_embed` against `Table::row` (times a
    /// scale) for every table kind it reads, and `dec_amax_part` / `dec_amax_fin` against
    /// `crate::sampler::argmax` (ties, NaNs, infinities, partial blocks).
    #[test]
    fn chain_embed_and_argmax_match_host() {
        use crate::model::Table;
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        let (embed, apart, afin) = (
            be.named_pipeline("dec_embed").unwrap(),
            be.named_pipeline("dec_amax_part").unwrap(),
            be.named_pipeline("dec_amax_fin").unwrap(),
        );
        let mut seed = 11u64;
        let (rows, n) = (9usize, 1024usize);
        // Arena: the token slot at float 0, the row at float 64; the logits after.
        let new_len: MsgNewBufLen = be.o.msg_send();
        let arena = unsafe { new_len(be.device, be.sels.new_buffer_len, (64 + n + 300_000 + 1024) * 4, 0) };
        assert!(!arena.is_null());
        let ap = f.contents(arena);
        let a = |i: usize| unsafe { (ap as *mut f32).add(i) };
        let w16: Vec<u16> = (0..rows * n).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect();
        let mut tables: Vec<(String, Table)> = Vec::new();
        for k in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q2_K,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_S,
        ] {
            let raw = crate::ggml::random_blocks(k, rows * n / k.block_size(), &mut seed);
            tables.push((format!("{k:?}"), Table::Gguf(GgufMatrix::from_bytes(k, &raw, rows, n).unwrap())));
        }
        // (Every scale byte, the zeros and the subnormal ones included.)
        let packed: Vec<u8> = (0..rows * n / 2).map(|_| (lcg(&mut seed).to_bits() >> 9) as u8).collect();
        let sc: Vec<u8> = (0..rows * n / 16).map(|_| (lcg(&mut seed).to_bits() >> 9) as u8).collect();
        tables.push((
            "nvfp4".into(),
            Table::Gguf(crate::model::nvfp4_blocks(&packed, &sc, 0.0137, rows, n).unwrap()),
        ));
        let mut w16p = PageVec::<u16>::zeroed(w16.len());
        w16p.copy_from_slice(&w16);
        let w16s: &'static [u16] = &Box::leak(Box::new(w16p))[..];
        tables.push(("bf16".into(), Table::Bf16(w16s)));
        tables.push(("q8".into(), Table::Q8(crate::quant::quantize_bf16(&w16, rows, n))));
        tables.push(("q4".into(), Table::Q4(crate::quant::quantize_q4(&w16, rows, n))));
        let mut q4a = crate::quant::quantize_q4(&w16, rows, n);
        let ov: Vec<u16> = (0..rows * n / 64).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect();
        let mut ovp = PageVec::<u16>::zeroed(ov.len());
        ovp.copy_from_slice(&ov);
        q4a.offsets = Some(crate::quant::Offsets {
            v: QBuf::from(ovp),
            group: 64,
        });
        tables.push(("q4 affine".into(), Table::Q4(q4a)));
        for (bits, group) in [(2usize, 64usize), (4, 64), (8, 32)] {
            let per = 32 / bits;
            let wb: Vec<u8> = (0..rows * n / per * 4)
                .map(|i| (lcg(&mut seed).to_bits() >> (i % 13)) as u8)
                .collect();
            let sb: Vec<u8> = (0..rows * n / group)
                .flat_map(|_| ((lcg(&mut seed).to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            let bb: Vec<u8> = (0..rows * n / group)
                .flat_map(|_| ((lcg(&mut seed).to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            let leak = |v: Vec<u8>| -> &'static [u8] {
                let mut p = PageVec::<u8>::zeroed(v.len());
                p.copy_from_slice(&v);
                &Box::leak(Box::new(p))[..]
            };
            let (wb, sb, bb) = (leak(wb), leak(sb), leak(bb));
            use crate::safetensors::TablePart::Mem;
            tables.push((
                format!("mlx {bits}-bit"),
                Table::Mlx {
                    parts: [Mem(wb), Mem(sb), Mem(bb)],
                    q: crate::safetensors::MlxQuant {
                        bits,
                        group,
                        ..Default::default()
                    },
                },
            ));
        }
        for (name, t) in &tables {
            let (mut shared, mut indirect) = (Vec::new(), Vec::new());
            let scale = if name.starts_with('Q') { 1.0 } else { 39.191835 };
            let p = be
                .embed_params(t, n, scale, 64, &mut shared, &mut indirect)
                .unwrap_or_else(|| panic!("{name}: no device table"));
            for row in [0usize, 4, rows - 1] {
                unsafe { *(ap as *mut u32) = row as u32 };
                let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| {
                    e.use_resources(&indirect);
                    e.pipe(embed);
                    e.buf(arena, 0, 0);
                    e.bytes(&p, 1);
                    e.dispatch(((n / 32).div_ceil(64), 1), 64);
                });
                assert!(ok);
                let mut want = vec![0f32; n];
                t.row(row, &mut want);
                want.iter_mut().for_each(|v| *v *= scale);
                for (i, &w) in want.iter().enumerate() {
                    let g = unsafe { *a(64 + i) };
                    assert!(g == w || (g.is_nan() && w.is_nan()), "{name} row {row} [{i}]: {g} vs {w}");
                }
            }
            for b in shared {
                if be.unwrap_shared(b) {
                    unsafe { (f.void)(b, f.s_release) };
                }
            }
        }
        // The argmax.
        let x0 = 64 + n;
        let part = x0 + 300_000;
        let mut cases: Vec<Vec<f32>> = Vec::new();
        for len in [1usize, 1000, 1024, 1025, 151_936, 262_144] {
            let v: Vec<f32> = (0..len).map(|_| lcg(&mut seed)).collect();
            cases.push(v.clone());
            // Ties: the same maximum at several indices, the first must win.
            let mut t = v.clone();
            for &i in &[len / 2, len / 3, len - 1, 7.min(len - 1)] {
                t[i] = 9.0;
            }
            cases.push(t);
            // NaNs never win; -inf everywhere gives 0.
            let mut nn = v.clone();
            for i in (0..len).step_by(3) {
                nn[i] = f32::NAN;
            }
            cases.push(nn);
            cases.push(vec![f32::NEG_INFINITY; len]);
            let mut inf = vec![f32::NEG_INFINITY; len];
            inf[len - 1] = -1e30;
            cases.push(inf);
            let mut pinf = v.clone();
            pinf[len / 4] = f32::INFINITY;
            pinf[len - 1] = f32::INFINITY;
            cases.push(pinf);
        }
        for (ci, v) in cases.iter().enumerate() {
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), a(x0), v.len()) };
            let p = AmP {
                n: v.len() as u32,
                x: x0 as u32,
                part: part as u32,
                tok: 1,
            };
            let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| {
                e.pipe(apart);
                e.buf(arena, 0, 0);
                e.bytes(&p, 1);
                e.dispatch((v.len().div_ceil(1024), 1), e.fit_pow2(256, 32));
                e.barrier();
                e.pipe(afin);
                e.buf(arena, 0, 0);
                e.bytes(&p, 1);
                e.dispatch((1, 1), e.fit(1024, 32));
            });
            assert!(ok);
            let got = unsafe { *(ap as *const u32).add(1) };
            assert_eq!(got, crate::sampler::argmax(v), "case {ci} ({} values)", v.len());
        }
        unsafe { (f.void)(arena, f.s_release) };
    }

    /// `dec_topk`'s SIMD-group path (each SIMD-group's top k, then the best of those) against its
    /// threadgroup rounds (`p.w` = 1) and a host reference: the same experts in the same order
    /// (ties to the lower index), weights within rounding of the host's softmax.
    #[test]
    fn dec_topk_paths_agree() {
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        let new_len: MsgNewBufLen = be.o.msg_send();
        let arena = unsafe { new_len(be.device, be.sels.new_buffer_len, 4096 * 4, 0) };
        assert!(!arena.is_null());
        let ap = f.contents(arena) as *mut f32;
        let mut seed = 3u64;
        for (n, k) in [
            (128usize, 8usize),
            (256, 8),
            (64, 4),
            (60, 6),
            (512, 4),
            (128, 1),
            (32, 32),
            (256, 2),
        ] {
            for case in 0..4 {
                let mut v: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 8.0).collect();
                if case == 1 {
                    // Ties among the best.
                    for i in [n / 2, n / 3, n - 1, 3] {
                        v[i] = 7.5;
                    }
                }
                if case == 2 {
                    // All in one SIMD-group.
                    for x in v.iter_mut().take(k.min(32)) {
                        *x += 20.0;
                    }
                }
                if case == 3 {
                    v.iter_mut().for_each(|x| *x = (*x * 2.0).round());
                }
                let scale: Vec<f32> = (0..n).map(|i| 0.5 + i as f32 / n as f32).collect();
                unsafe {
                    std::ptr::copy_nonoverlapping(v.as_ptr(), ap, n);
                    std::ptr::copy_nonoverlapping(scale.as_ptr(), ap.add(2048), n);
                }
                let mut outs = Vec::new();
                for slow in [0u32, 1] {
                    let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| {
                        // (The kernel a plan is given for `n` experts on this device.)
                        let (pipe, threads) = be.topk_kernel("dec_topk", n).expect("a top-k kernel");
                        e.pipe(pipe);
                        e.buf(arena, 0, 0);
                        e.buf(arena, 1024 * 4, 1);
                        e.bytes(&[n as u32, k as u32, 1u32, slow], 2);
                        e.buf(arena, 2048 * 4, 3);
                        e.dispatch((1, 1), threads);
                    });
                    assert!(ok);
                    outs.push(unsafe { std::slice::from_raw_parts(ap.add(1024), 2 * k).to_vec() });
                }
                // The host: k rounds of the largest value, the lowest index holding it.
                let mut ids: Vec<usize> = (0..n).collect();
                ids.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
                let ids = &ids[..k];
                let m = v[ids[0]];
                let e: Vec<f64> = ids.iter().map(|&i| ((v[i] - m) as f64).exp()).collect();
                let s: f64 = e.iter().sum();
                for (pi, o) in outs.iter().enumerate() {
                    for j in 0..k {
                        assert_eq!(o[j].to_bits() as usize, ids[j], "n {n} k {k} case {case} path {pi} pick {j}");
                        let want = e[j] / s * scale[ids[j]] as f64;
                        assert!(
                            (o[k + j] as f64 - want).abs() <= 1e-6 * want.abs().max(1e-3),
                            "n {n} k {k} case {case} path {pi} weight {j}: {} vs {want}",
                            o[k + j]
                        );
                    }
                }
            }
        }
        unsafe { (f.void)(arena, f.s_release) };
    }

    /// Mamba-2's chunked scan (`pf_ssd_chunk` + `pf_ssd_state`) against the token-by-token
    /// `dec_mamba2_t`: outputs and final states agree to float32 rounding (sums in another order),
    /// over two whole chunks and a partial one.
    #[test]
    fn mamba2_chunked_scan_matches_recurrence() {
        let Ok(be) = MetalBackend::new() else { return };
        let (Some(chunk), Some(scan)) = (be.named_pipeline("pf_ssd_chunk"), be.named_pipeline("pf_ssd_state")) else {
            return;
        };
        let f = Fns::new(&be);
        let new_len: MsgNewBufLen = be.o.msg_send();
        let (nh, hd, ng, ns, t) = (4usize, 64usize, 2usize, 128usize, 150usize);
        let inner = nh * hd;
        let (sx, sz) = (inner + 2 * ng * ns + 64, inner + nh + 60);
        let rows = t.next_multiple_of(SSD_L);
        let o_x = 0;
        let o_z = o_x + rows * sx;
        let o_y1 = o_z + rows * sz;
        let o_y2 = o_y1 + rows * inner;
        let o_s1 = o_y2 + rows * inner;
        let o_s2 = o_s1 + nh * hd * ns;
        let o_c = o_s2 + nh * hd * ns;
        let o_d = (o_c + 3 * nh).next_multiple_of(64);
        let n_all = o_d + rows.div_ceil(SSD_L) * nh * hd * ns;
        let arena = unsafe { new_len(be.device, be.sels.new_buffer_len, n_all * 4, 0) };
        assert!(!arena.is_null());
        let a = unsafe { std::slice::from_raw_parts_mut(f.contents(arena) as *mut f32, n_all) };
        let mut seed = 5u64;
        for v in a[..o_y1].iter_mut() {
            *v = lcg(&mut seed);
        }
        for i in 0..nh * hd * ns {
            let v = lcg(&mut seed);
            a[o_s1 + i] = v;
            a[o_s2 + i] = v;
        }
        for h in 0..nh {
            a[o_c + h] = -(0.5 + 4.0 * lcg(&mut seed).abs());
            a[o_c + nh + h] = lcg(&mut seed);
            a[o_c + 2 * nh + h] = lcg(&mut seed) - 1.0;
        }
        let p = Mamba2Params {
            nh: nh as u32,
            hd: hd as u32,
            ng: ng as u32,
            ns: ns as u32,
            dt_min: 0.0,
            dt_max: f32::INFINITY,
            _p0: 0,
            _p1: 0,
        };
        let ts = [t as u32, sx as u32, sz as u32, inner as u32];
        let multi = be.named_pipeline("dec_mamba2_t").unwrap();
        let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| {
            e.pipe(multi);
            e.buf(arena, o_x * 4, 0);
            e.buf(arena, o_z * 4, 1);
            e.buf(arena, (o_z + inner) * 4, 2);
            e.buf(arena, o_y1 * 4, 3);
            e.buf(arena, o_s1 * 4, 4);
            e.buf(arena, o_c * 4, 5);
            e.bytes(&p, 6);
            e.bytes(&ts, 7);
            {
                let th = e.fit(256, 32);
                e.dispatch((nh, hd.div_ceil(th / 32)), th);
            }
            e.barrier();
            e.pipe(chunk);
            e.buf(arena, o_x * 4, 0);
            e.buf(arena, (o_z + inner) * 4, 1);
            e.buf(arena, o_y2 * 4, 2);
            e.buf(arena, o_d * 4, 3);
            e.buf(arena, o_c * 4, 4);
            e.bytes(&p, 5);
            e.bytes(&ts, 6);
            e.dispatch((t.div_ceil(SSD_L), nh), 128);
            e.barrier();
            e.pipe(scan);
            e.buf(arena, o_x * 4, 0);
            e.buf(arena, o_z * 4, 1);
            e.buf(arena, o_y2 * 4, 2);
            e.buf(arena, o_d * 4, 3);
            e.buf(arena, o_c * 4, 4);
            e.bytes(&p, 5);
            e.bytes(&ts, 6);
            e.buf(arena, o_s2 * 4, 7);
            e.buf(arena, (o_z + inner) * 4, 8);
            e.dispatch((nh, hd / SSD_RB), 128);
        });
        assert!(ok);
        let rel = |o1: usize, o2: usize, n: usize| {
            let (mut d, mut m) = (0f64, 0f64);
            for i in 0..n {
                let (x, y) = (a[o1 + i] as f64, a[o2 + i] as f64);
                assert!(y.is_finite());
                d += (x - y) * (x - y);
                m += x * x;
            }
            (d / m).sqrt()
        };
        let ry = rel(o_y1, o_y2, t * inner);
        let rs = rel(o_s1, o_s2, nh * hd * ns);
        assert!(ry < 1e-5 && rs < 1e-5, "chunked scan: outputs {ry:e}, states {rs:e}");
        unsafe { (f.void)(arena, f.s_release) };
    }

    /// The Gated DeltaNet rule on threadgroups of `max(hdk, hdv)` threads (`dec_gdn_rule_s`,
    /// `dec_gdn_rule_ts`: what a plan takes where the device's pipeline of `dec_gdn_rule`
    /// takes fewer than `hdk / 32 * hdv` threads a threadgroup, as the paravirtual GPU of
    /// macOS virtual machines does: 448 against Qwen3.5's 512) against the kernel that keeps
    /// the state in registers, where this device takes both: the same outputs and states
    /// within rounding (1e-5 of their scale; the compiler contracts the two kernels'
    /// products otherwise, so not the same bits), one token and three. And the kernels a
    /// plan is given are ones the device takes.
    #[test]
    fn gdn_rule_on_fewer_threads_matches() {
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        let new_len: MsgNewBufLen = be.o.msg_send();
        let real = |p: Id| be.guard.device_limit(p);
        let (mut compared, mut worst) = (0, 0f32);
        for (nk, nv, hdk, hdv) in [
            (2usize, 4usize, 128usize, 128usize),
            (2, 2, 64, 128),
            (1, 2, 256, 64),
            (2, 2, 32, 96),
            (1, 1, 128, 32),
        ] {
            // What a plan is given: within what the pipelines take.
            let Some((p1, pt, threads)) = be.gdn_rule_kernels(hdk, hdv, true) else {
                eprintln!("[no Gated DeltaNet rule kernel for heads of {hdk} by {hdv} on this device]");
                continue;
            };
            let pt = pt.unwrap();
            assert!(
                real(p1) >= threads && real(pt) >= threads,
                "heads of {hdk} by {hdv}: {threads} threads a threadgroup, the pipelines take {} and {}",
                real(p1),
                real(pt)
            );
            let (wide, wide_t) = (
                be.named_pipeline("dec_gdn_rule").unwrap(),
                be.named_pipeline("dec_gdn_rule_t").unwrap(),
            );
            let (narrow, narrow_t) = (
                be.named_pipeline("dec_gdn_rule_s").unwrap(),
                be.named_pipeline("dec_gdn_rule_ts").unwrap(),
            );
            let (tw, tn) = (hdk / 32 * hdv, hdk.max(hdv));
            assert!(
                real(narrow) >= tn && real(narrow_t) >= tn,
                "the kernel on {tn} threads: {}",
                real(narrow)
            );
            // (`OXINFER_METAL_MAX_THREADS`: the dispatches are held to it.)
            if be.max_threads(narrow) < tn || be.max_threads(narrow_t) < tn {
                eprintln!("[heads of {hdk} by {hdv}: no kernel on {tn} threads under OXINFER_METAL_MAX_THREADS]");
                continue;
            }
            if be.max_threads(wide) < tw || be.max_threads(wide_t) < tw {
                // (Only the narrow kernels run here: nothing to hold them against but the
                // models' own comparisons with the CPU.)
                eprintln!(
                    "[heads of {hdk} by {hdv}: this device takes {} threads of dec_gdn_rule, not {tw}]",
                    real(wide)
                );
                continue;
            }
            let (key_dim, vd, t) = (nk * hdk, nv * hdv, 3usize);
            // Per token: c [2 key_dim + vd], then z [vd], b [nv], a [nv] in one row.
            let (sc, sp) = (2 * key_dim + vd + 32, vd + 2 * nv + 32);
            let ns = nv * hdk * hdv;
            let o_c = 0;
            let o_p = o_c + t * sc;
            let o_cst = o_p + t * sp;
            // (The outputs and the states of the two runs.)
            let o_out = [o_cst + 2 * nv + hdv, o_cst + 2 * nv + hdv + t * vd];
            let o_st = [o_out[1] + t * vd, o_out[1] + t * vd + ns];
            let n_all = o_st[1] + ns;
            let arena = unsafe { new_len(be.device, be.sels.new_buffer_len, n_all * 4, 0) };
            assert!(!arena.is_null());
            let a = unsafe { std::slice::from_raw_parts_mut(f.contents(arena) as *mut f32, n_all) };
            let p = GdnRuleParams {
                nk: nk as u32,
                nv: nv as u32,
                key_dim: key_dim as u32,
                tiled: 0,
                eps: 1e-6,
                qscale: (hdk as f32).powf(-0.5),
                hdk: hdk as u32,
                hdv: hdv as u32,
            };
            for multi in [false, true] {
                let mut seed = 11u64 + hdk as u64;
                for v in a[..o_out[0]].iter_mut() {
                    *v = lcg(&mut seed);
                }
                for i in 0..ns {
                    let v = lcg(&mut seed);
                    a[o_st[0] + i] = v;
                    a[o_st[1] + i] = v;
                }
                let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| {
                    for (run, (one, many, threads)) in [(wide, wide_t, tw), (narrow, narrow_t, tn)].into_iter().enumerate() {
                        let bind = |pipe: Id, tok: usize| {
                            e.pipe(pipe);
                            e.buf(arena, (o_c + tok * sc) * 4, 0);
                            e.buf(arena, (o_p + tok * sp) * 4, 1);
                            e.buf(arena, (o_p + tok * sp + vd) * 4, 2);
                            e.buf(arena, (o_p + tok * sp + vd + nv) * 4, 3);
                            e.buf(arena, (o_out[run] + tok * vd) * 4, 4);
                            e.buf(arena, o_st[run] * 4, 5);
                            e.buf(arena, o_cst * 4, 6);
                            e.bytes(&p, 7);
                        };
                        if multi {
                            bind(many, 0);
                            e.bytes(&[t as u32, sc as u32, sp as u32, vd as u32], 8);
                            e.dispatch((nv, 1), threads);
                        } else {
                            for tok in 0..t {
                                bind(one, tok);
                                e.buf(arena, o_st[run] * 4, 8);
                                e.dispatch((nv, 1), threads);
                                e.barrier();
                            }
                        }
                        e.barrier();
                    }
                });
                assert!(ok);
                let far = |o1: usize, o2: usize, n: usize| {
                    let scale = a[o1..o1 + n].iter().fold(0f32, |m, v| m.max(v.abs()));
                    assert!(scale.is_finite() && scale > 0.0);
                    a[o1..o1 + n]
                        .iter()
                        .zip(&a[o2..o2 + n])
                        .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
                        / scale
                };
                let (fo, fs) = (far(o_out[0], o_out[1], t * vd), far(o_st[0], o_st[1], ns));
                assert!(
                    fo < 1e-5 && fs < 1e-5,
                    "heads of {hdk} by {hdv}, multi {multi}: outputs {fo:e}, states {fs:e} of their scale apart"
                );
                compared += 1;
                worst = worst.max(fo).max(fs);
            }
            unsafe { (f.void)(arena, f.s_release) };
        }
        eprintln!("[the Gated DeltaNet rule on fewer threads: {compared} runs compared, at most {worst:.1e} of their scale apart]");
    }

    /// Nemotron-H's multi-token kernels give each token the bits of its one-token step:
    /// `dec_mamba2_t` against `dec_mamba2` token by token (outputs and state), the biased
    /// convolutions (`dec_gdn_conv_t`, `pf_conv` + `pf_conv_state`) against `dec_mamba_conv`, and
    /// `pf_topk`'s sigmoid routing against `dec_topk`'s.
    #[test]
    fn nemotron_multi_token_kernels_match_one_token() {
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        let new_len: MsgNewBufLen = be.o.msg_send();
        const N: usize = 1 << 20;
        let arena = unsafe { new_len(be.device, be.sels.new_buffer_len, N * 4, 0) };
        assert!(!arena.is_null());
        let ap = f.contents(arena) as *mut f32;
        let a = unsafe { std::slice::from_raw_parts_mut(ap, N) };
        let mut seed = 11u64;
        let run = |enc: &dyn Fn(&FastEnc)| {
            let (ok, _) = run_concurrent(&be, &f, std::slice::from_ref(&(0..1)), |e, _| enc(e));
            assert!(ok);
        };
        // ---- Mamba-2: nh 8 heads of 16, 2 groups of state 64, 5 tokens.
        let (nh, hd, ng, ns, t) = (8usize, 16usize, 2usize, 64usize, 5usize);
        let inner = nh * hd;
        let cd = inner + 2 * ng * ns;
        let (sx, sz) = (cd + 3, inner + nh + 5);
        // Offsets (floats): xbc rows, z / dt rows, outputs (one-token, multi), states, constants.
        let (o_x, o_z, o_y1, o_y2, o_s1, o_s2, o_c) = (0, 8192, 16384, 24576, 32768, 65536, 98304);
        for v in a[..o_y1].iter_mut() {
            *v = lcg(&mut seed) * 2.0;
        }
        for i in 0..nh * hd * ns {
            let v = lcg(&mut seed);
            a[o_s1 + i] = v;
            a[o_s2 + i] = v;
        }
        for h in 0..nh {
            a[o_c + h] = -(0.5 + lcg(&mut seed)).abs();
            a[o_c + nh + h] = lcg(&mut seed);
            a[o_c + 2 * nh + h] = lcg(&mut seed);
        }
        let p = Mamba2Params {
            nh: nh as u32,
            hd: hd as u32,
            ng: ng as u32,
            ns: ns as u32,
            dt_min: 0.0,
            dt_max: f32::INFINITY,
            _p0: 0,
            _p1: 0,
        };
        let one = be.named_pipeline("dec_mamba2").unwrap();
        let multi = be.named_pipeline("dec_mamba2_t").unwrap();
        for j in 0..t {
            run(&|e| {
                e.pipe(one);
                e.buf(arena, (o_x + j * sx) * 4, 0);
                e.buf(arena, (o_z + j * sz) * 4, 1);
                e.buf(arena, (o_z + j * sz + inner) * 4, 2);
                e.buf(arena, (o_y1 + j * inner) * 4, 3);
                e.buf(arena, o_s1 * 4, 4);
                e.buf(arena, o_c * 4, 5);
                e.bytes(&p, 6);
                e.buf(arena, o_s1 * 4, 7);
                e.dispatch((nh, 1), e.fit(256, 32));
            });
        }
        run(&|e| {
            e.pipe(multi);
            e.buf(arena, o_x * 4, 0);
            e.buf(arena, o_z * 4, 1);
            e.buf(arena, (o_z + inner) * 4, 2);
            e.buf(arena, o_y2 * 4, 3);
            e.buf(arena, o_s2 * 4, 4);
            e.buf(arena, o_c * 4, 5);
            e.bytes(&p, 6);
            e.bytes(&[t as u32, sx as u32, sz as u32, inner as u32], 7);
            {
                let th = e.fit(256, 32);
                e.dispatch((nh, hd.div_ceil(th / 32)), th);
            }
        });
        let bits = |a: &[f32], o: usize, n: usize| a[o..o + n].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(a, o_y1, t * inner), bits(a, o_y2, t * inner), "mamba2 outputs");
        assert_eq!(bits(a, o_s1, nh * hd * ns), bits(a, o_s2, nh * hd * ns), "mamba2 states");
        assert!(a[o_y1..o_y1 + t * inner].iter().all(|v| v.is_finite()));
        // ---- The biased convolution: 3 channels' blocks of 300, kernel 4, 6 tokens.
        let (dim, kc, t) = (300usize, 4usize, 6usize);
        let (o_x, o_w, o_b, o_y1, o_y2, o_y3, o_s1, o_s2, o_s3) = (0, 4096, 8192, 16384, 20480, 24576, 32768, 36864, 40960);
        for v in a[..o_y1].iter_mut() {
            *v = lcg(&mut seed);
        }
        for i in 0..(kc - 1) * dim {
            let v = lcg(&mut seed);
            a[o_s1 + i] = v;
            a[o_s2 + i] = v;
            a[o_s3 + i] = v;
        }
        let gc = [dim as u32, kc as u32];
        let one = be.named_pipeline("dec_mamba_conv").unwrap();
        for j in 0..t {
            run(&|e| {
                e.pipe(one);
                e.buf(arena, (o_x + j * dim) * 4, 0);
                e.buf(arena, (o_y1 + j * dim) * 4, 1);
                e.buf(arena, o_s1 * 4, 2);
                e.buf(arena, o_w * 4, 3);
                e.bytes(&gc, 4);
                e.buf(arena, o_s1 * 4, 5);
                e.buf(arena, o_b * 4, 6);
                e.dispatch_flat(dim, 1, 256);
            });
        }
        let multi = be.named_pipeline("dec_gdn_conv_t").unwrap();
        run(&|e| {
            e.pipe(multi);
            e.buf(arena, o_x * 4, 0);
            e.buf(arena, o_y2 * 4, 1);
            e.buf(arena, o_s2 * 4, 2);
            e.buf(arena, o_w * 4, 3);
            e.bytes(&gc, 4);
            e.bytes(&[t as u32, dim as u32, dim as u32, 1], 5);
            e.buf(arena, o_b * 4, 6);
            e.dispatch_flat(dim, 1, 256);
        });
        let (conv, shift) = (be.named_pipeline("pf_conv").unwrap(), be.named_pipeline("pf_conv_state").unwrap());
        run(&|e| {
            e.pipe(conv);
            e.buf(arena, o_x * 4, 0);
            e.buf(arena, o_y3 * 4, 1);
            e.buf(arena, o_s3 * 4, 2);
            e.buf(arena, o_w * 4, 3);
            e.bytes(&gc, 4);
            e.bytes(&[t as u32, dim as u32, dim as u32, 1], 5);
            e.buf(arena, o_b * 4, 6);
            e.dispatch_flat(dim, t, 256);
            e.barrier();
            e.pipe(shift);
            e.dispatch_flat(dim, 1, 256);
        });
        assert_eq!(bits(a, o_y1, t * dim), bits(a, o_y2, t * dim), "dec_gdn_conv_t with a bias");
        assert_eq!(bits(a, o_y1, t * dim), bits(a, o_y3, t * dim), "pf_conv with a bias");
        assert_eq!(bits(a, o_s1, (kc - 1) * dim), bits(a, o_s2, (kc - 1) * dim));
        assert_eq!(bits(a, o_s1, (kc - 1) * dim), bits(a, o_s3, (kc - 1) * dim));
        // ---- Sigmoid routing: 128 experts, top 6, the bias then the scale.
        let (n, k) = (128usize, 6usize);
        for v in a[..n].iter_mut() {
            *v = lcg(&mut seed) * 6.0;
        }
        for i in 0..n {
            a[1024 + i] = lcg(&mut seed) * 0.1;
        }
        a[1024 + n] = 2.5;
        let (topk, threads) = be.topk_kernel("dec_topk", n).unwrap();
        run(&|e| {
            e.pipe(topk);
            e.buf(arena, 0, 0);
            e.buf(arena, 2048 * 4, 1);
            e.bytes(&[n as u32, k as u32, 2u32, 0], 2);
            e.buf(arena, 1024 * 4, 3);
            e.dispatch((1, 1), threads);
        });
        let (pf, threads) = be.topk_kernel("pf_topk", n).unwrap();
        run(&|e| {
            e.pipe(pf);
            e.buf(arena, 0, 0);
            e.buf(arena, 3072 * 4, 1);
            e.bytes(&[n as u32, k as u32, 2u32, 0], 2);
            e.buf(arena, 1024 * 4, 3);
            e.bytes(&[n as u32, 2 * k as u32, 0, 0], 4);
            e.dispatch((1, 1), threads);
        });
        assert_eq!(bits(a, 2048, 2 * k), bits(a, 3072, 2 * k), "pf_topk sigmoid routing");
        // The host: the top k of sigmoid + bias, their sigmoids renormalized, times the scale.
        let sig = |x: f32| 1.0 / (1.0 + (-x as f64).exp());
        let mut ids: Vec<usize> = (0..n).collect();
        ids.sort_by(|&x, &y| (sig(a[y]) + a[1024 + y] as f64).total_cmp(&(sig(a[x]) + a[1024 + x] as f64)));
        let tot: f64 = ids[..k].iter().map(|&i| sig(a[i])).sum();
        for j in 0..k {
            assert_eq!(a[2048 + j].to_bits() as usize, ids[j]);
            let want = sig(a[ids[j]]) / tot * 2.5;
            assert!((a[2048 + k + j] as f64 - want).abs() < 1e-5, "weight {j}");
        }
        unsafe { (f.void)(arena, f.s_release) };
    }

    /// Encodes a multi-token matvec (`mvk_*`, pipeline, rows per threadgroup, SIMD-groups per row)
    /// of `ntok` tokens (x / y rows `sx` / `sy` floats apart, the gates at `gate`, `sy` apart).
    #[allow(clippy::too_many_arguments)]
    fn encode_mvk(
        e: &FastEnc,
        (pipe, nr, threads): (Id, usize, usize),
        w: &MvWeight,
        w2: Option<&MvWeight>,
        mode: MvMode,
        ntok: usize,
        x: (Id, usize),
        y: (Id, usize),
        gate: (Id, usize),
        sx: usize,
        sy: usize,
    ) {
        let w2 = w2.unwrap_or(w);
        let p = MvkParams {
            m: MvParams {
                n_out: w.n_out as u32,
                n_in: w.n_in as u32,
                mode: mode as u32,
                rows_per_tg: nr as u32,
                w_off: w.data_off,
                s_off: w.scales_off,
                w2_off: w2.data_off,
                s2_off: w2.scales_off,
                o_off: w.offs_off,
                o2_off: w2.offs_off,
                gpr: w.gpr,
                gk: w.gk,
                ..Default::default()
            },
            ntok: ntok as u32,
            sx: sx as u32,
            sy: sy as u32,
            sgate: sy as u32,
        };
        e.pipe(pipe);
        e.buf(w.data, 0, 0);
        e.buf(w.scales, 0, 1);
        e.buf(x.0, x.1, 2);
        e.buf(y.0, y.1, 3);
        e.bytes(&p, 4);
        e.buf(w2.data, 0, 5);
        e.buf(w2.scales, 0, 6);
        e.buf(w.offs, 0, 7);
        e.buf(w2.offs, 0, 8);
        e.buf(gate.0, gate.1, 9);
        e.dispatch((w.n_out.div_ceil(nr), 1), threads);
    }

    /// Encodes a fast verification matmul (`fv_*`) of `ntok` tokens (x / y rows `sx` / `sy`
    /// floats apart, the gates at `gate`, `sy` apart).
    #[allow(clippy::too_many_arguments)]
    fn encode_fv(
        e: &FastEnc,
        (pipe, rows, threads): (Id, usize, usize),
        w: &MvWeight,
        w2: Option<&MvWeight>,
        mode: MvMode,
        ntok: usize,
        x: (Id, usize),
        y: (Id, usize),
        gate: (Id, usize),
        sx: usize,
        sy: usize,
    ) {
        let w2 = w2.unwrap_or(w);
        let p = MvkParams {
            m: MvParams {
                n_out: w.n_out as u32,
                n_in: w.n_in as u32,
                mode: mode as u32,
                rows_per_tg: rows as u32,
                w_off: w.data_off,
                s_off: w.scales_off,
                w2_off: w2.data_off,
                s2_off: w2.scales_off,
                o_off: w.offs_off,
                o2_off: w2.offs_off,
                gpr: w.gpr,
                gk: w.gk,
                ..Default::default()
            },
            ntok: ntok as u32,
            sx: sx as u32,
            sy: sy as u32,
            sgate: sy as u32,
        };
        e.pipe(pipe);
        e.buf(w.data, 0, 0);
        e.buf(w.scales, 0, 1);
        e.buf(x.0, x.1, 2);
        e.buf(y.0, y.1, 3);
        e.bytes(&p, 4);
        e.buf(w2.data, 0, 5);
        e.buf(w2.scales, 0, 6);
        e.buf(w.offs, 0, 7);
        e.buf(w2.offs, 0, 8);
        e.buf(gate.0, gate.1, 9);
        e.dispatch((w.n_out.div_ceil(rows), 1), threads);
    }

    /// The fast verification matmuls agree with the single-token kernels up to rounding (they
    /// sum in another order), in every mode, for token counts within and across 8-token tiles.
    #[test]
    fn decode_fv_matches_single_token() {
        const FV_TOL: f32 = 1e-4;
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        let (n_out, n_in) = (37, 512);
        let mut seed = 11u64;
        for ntok in [2usize, 8, 13] {
            let fmts = [
                MvFmt::Bf16,
                MvFmt::Q8,
                MvFmt::Q4,
                MvFmt::Gguf(GgmlType::F16),
                MvFmt::Gguf(GgmlType::Q4_0),
                MvFmt::Gguf(GgmlType::Q8_0),
                MvFmt::Gguf(GgmlType::Q4_K),
                MvFmt::Gguf(GgmlType::Q5_K),
                MvFmt::Gguf(GgmlType::Q6_K),
                MvFmt::Gguf(GgmlType::IQ4_XS),
            ];
            for fmt in fmts {
                let (d1, s1, _) = matrix(fmt, n_out, n_in, &mut seed);
                let (d2, s2, _) = matrix(fmt, n_out, n_in, &mut seed);
                let dl = d1.len().next_multiple_of(4096);
                let sl = s1.len().next_multiple_of(4096);
                let mut data = PageVec::<u8>::zeroed(2 * dl);
                let mut sc = PageVec::<u8>::zeroed(2 * sl);
                data[..d1.len()].copy_from_slice(&d1);
                data[dl..dl + d2.len()].copy_from_slice(&d2);
                sc[..s1.len()].copy_from_slice(&s1);
                sc[sl..sl + s2.len()].copy_from_slice(&s2);
                let db = be.wrap(data.as_ptr(), data.len()).unwrap();
                let sb = be.wrap(sc.as_ptr(), sc.len()).unwrap();
                let wt = |i: usize| MvWeight {
                    fmt,
                    n_out,
                    n_in,
                    data: db.id,
                    data_off: (db.offset_bytes + i * dl) as u64,
                    scales: sb.id,
                    scales_off: (sb.offset_bytes + i * sl) as u64,
                    offs: db.id,
                    offs_off: 0,
                    gpr: match fmt {
                        MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                        MvFmt::Bf16 => (n_in * 2) as u32,
                        _ => 0,
                    },
                    gk: 0,
                };
                // x rows for every token of the 8-token tiles the kernel reads.
                let (sx, sy) = (n_in + 16, n_out + 3);
                let x: Vec<f32> = (0..ntok.next_multiple_of(8) * sx).map(|_| lcg(&mut seed)).collect();
                let y0: Vec<f32> = (0..ntok * sy).map(|_| lcg(&mut seed)).collect();
                let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
                let st = &mut *st;
                assert!(be.ensure_staging(st, x.len() * 4, ntok * sy * 4));
                let tt = if ntok <= 8 { 8 } else { 16 };
                let Some(fpipe) = be.fv_pipe(&wt(0), tt) else {
                    assert!(!FV_FORMATS.contains(&fmt), "{fmt:?}: no fast kernel");
                    continue;
                };
                let (nr, ks) = mv_variant(fmt, n_in);
                let pipe = be.mv_pipe(fmt, nr, ks).unwrap();
                for mode in [MvMode::Store, MvMode::Add, MvMode::SiluPair, MvMode::GeluPair, MvMode::AddGated] {
                    let up = wt(1);
                    let pair = matches!(mode, MvMode::SiluPair | MvMode::GeluPair).then_some(&up);
                    let reset = || unsafe {
                        std::ptr::copy_nonoverlapping(x.as_ptr(), f.contents(st.x) as *mut f32, x.len());
                        std::ptr::copy_nonoverlapping(y0.as_ptr(), f.contents(st.y) as *mut f32, y0.len());
                    };
                    reset();
                    let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                        for j in 0..ntok {
                            encode_mv(
                                e,
                                pipe,
                                nr,
                                ks,
                                &wt(0),
                                pair,
                                (st.x, j * sx * 4),
                                (st.y, j * sy * 4),
                                mode,
                                (st.y, (j * sy + n_out) * 4),
                            );
                        }
                    });
                    assert!(ok);
                    let want: Vec<f32> = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, y0.len()) }.to_vec();
                    reset();
                    let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                        encode_fv(e, fpipe, &wt(0), pair, mode, ntok, (st.x, 0), (st.y, 0), (st.y, n_out * 4), sx, sy);
                    });
                    assert!(ok);
                    let got = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, y0.len()) };
                    for j in 0..ntok {
                        let scale = want[j * sy..j * sy + n_out].iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
                        for r in 0..n_out {
                            let (a, b) = (got[j * sy + r], want[j * sy + r]);
                            assert!(
                                (a - b).abs() <= FV_TOL * scale,
                                "{fmt:?} {mode:?} {ntok} tokens: token {j} row {r}: {a} vs {b}"
                            );
                        }
                        // The gate slots after the rows are left alone.
                        assert_eq!(got[j * sy + n_out].to_bits(), y0[j * sy + n_out].to_bits());
                    }
                }
                for b in [db.id, sb.id] {
                    unsafe { (f.void)(b, f.s_release) };
                }
            }
        }
    }

    /// A token's row of the fast verification matmuls has the same bits whatever pass it is in:
    /// alone, first or last of a pass of any length, in either token tile and on the kernels
    /// of 8 and of 16 tokens. (What a decoder that runs every round on them relies on for a
    /// reply that does not follow the lengths of its rounds.)
    #[test]
    fn decode_fv_rows_do_not_depend_on_the_pass() {
        let Ok(be) = MetalBackend::new() else { return };
        let f = Fns::new(&be);
        const ALL: usize = 16;
        let mut seed = 23u64;
        for (n_out, n_in) in [(37usize, 512usize), (70, 256)] {
            for fmt in FV_FORMATS {
                let (d1, s1, _) = matrix(fmt, n_out, n_in, &mut seed);
                let (d2, s2, _) = matrix(fmt, n_out, n_in, &mut seed);
                let dl = d1.len().next_multiple_of(4096);
                let sl = s1.len().next_multiple_of(4096);
                let mut data = PageVec::<u8>::zeroed(2 * dl);
                let mut sc = PageVec::<u8>::zeroed(2 * sl);
                data[..d1.len()].copy_from_slice(&d1);
                data[dl..dl + d2.len()].copy_from_slice(&d2);
                sc[..s1.len()].copy_from_slice(&s1);
                sc[sl..sl + s2.len()].copy_from_slice(&s2);
                let db = be.wrap(data.as_ptr(), data.len()).unwrap();
                let sb = be.wrap(sc.as_ptr(), sc.len()).unwrap();
                let wt = |i: usize| MvWeight {
                    fmt,
                    n_out,
                    n_in,
                    data: db.id,
                    data_off: (db.offset_bytes + i * dl) as u64,
                    scales: sb.id,
                    scales_off: (sb.offset_bytes + i * sl) as u64,
                    offs: db.id,
                    offs_off: 0,
                    gpr: match fmt {
                        MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                        MvFmt::Bf16 => (n_in * 2) as u32,
                        _ => 0,
                    },
                    gk: 0,
                };
                let (sx, sy) = (n_in + 16, n_out + 3);
                let x: Vec<f32> = (0..ALL * sx).map(|_| lcg(&mut seed)).collect();
                let y0: Vec<f32> = (0..ALL * sy).map(|_| lcg(&mut seed)).collect();
                let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
                let st = &mut *st;
                assert!(be.ensure_staging(st, x.len() * 4, y0.len() * 4));
                for mode in [MvMode::Store, MvMode::Add, MvMode::SiluPair, MvMode::GeluPair, MvMode::AddGated] {
                    let up = wt(1);
                    let pair = matches!(mode, MvMode::SiluPair | MvMode::GeluPair).then_some(&up);
                    // Tokens `from..from + ntok` as one pass.
                    let pass = |from: usize, ntok: usize| -> Vec<u32> {
                        unsafe {
                            std::ptr::copy_nonoverlapping(x.as_ptr(), f.contents(st.x) as *mut f32, x.len());
                            std::ptr::copy_nonoverlapping(y0.as_ptr(), f.contents(st.y) as *mut f32, y0.len());
                        }
                        let fpipe = be.fv_pipe(&wt(0), if ntok <= 8 { 8 } else { 16 }).unwrap();
                        let (xo, yo) = (from * sx * 4, from * sy * 4);
                        let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                            encode_fv(
                                e,
                                fpipe,
                                &wt(0),
                                pair,
                                mode,
                                ntok,
                                (st.x, xo),
                                (st.y, yo),
                                (st.y, yo + n_out * 4),
                                sx,
                                sy,
                            );
                        });
                        assert!(ok);
                        let y = unsafe { std::slice::from_raw_parts(f.contents(st.y) as *const f32, y0.len()) };
                        y[from * sy..(from + ntok) * sy].iter().map(|v| v.to_bits()).collect()
                    };
                    let whole = pass(0, ALL);
                    for (from, ntok) in [
                        (0usize, 1usize),
                        (0, 2),
                        (0, 8),
                        (0, 9),
                        (3, 4),
                        (5, 3),
                        (1, 8),
                        (7, 1),
                        (8, 8),
                        (2, 13),
                        (15, 1),
                        (6, 2),
                    ] {
                        let got = pass(from, ntok);
                        for j in 0..ntok {
                            assert!(
                                got[j * sy..(j + 1) * sy] == whole[(from + j) * sy..(from + j + 1) * sy],
                                "{fmt:?} {mode:?} {n_out} x {n_in}: token {} in a pass of {ntok} from {from}",
                                from + j
                            );
                        }
                    }
                }
                for b in [db.id, sb.id] {
                    unsafe { (f.void)(b, f.s_release) };
                }
            }
        }
    }

    /// Fast verification matmul times against the single-token kernel
    /// (`cargo test --release --lib decode_fv_bench -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn decode_fv_bench() {
        let be = MetalBackend::new().unwrap();
        let mut seed = 9u64;
        let fmts: Vec<MvFmt> = match std::env::var("OXINFER_MV_FMTS") {
            Ok(v) => v
                .split(',')
                .map(|k| match k {
                    "bf" => MvFmt::Bf16,
                    "q8" => MvFmt::Q8,
                    "q4" => MvFmt::Q4,
                    k => MvFmt::Gguf(GGUF_GPU_TYPES.iter().copied().find(|t| t.name() == k).unwrap()),
                })
                .collect(),
            Err(_) => vec![
                MvFmt::Bf16,
                MvFmt::Q8,
                MvFmt::Q4,
                MvFmt::Gguf(GgmlType::Q8_0),
                MvFmt::Gguf(GgmlType::Q4_K),
            ],
        };
        for fmt in fmts {
            for (n_out, n_in) in [(4096, 4096), (12288, 4096), (4096, 12288), (17408, 5120), (151936, 4096)] {
                let (d, sc, _) = matrix(fmt, n_out.min(17408), n_in, &mut seed);
                // The LM head shape repeats its first rows (the timing only needs the bytes).
                let rep = n_out.div_ceil(17408);
                let one = d.len();
                let d: Vec<u8> = d.iter().copied().cycle().take(one * rep).collect();
                let sc: Vec<u8> = sc.iter().copied().cycle().take(sc.len() * rep).collect();
                let copies = (512usize << 20).div_ceil(d.len()).clamp(1, 32);
                let (dl, sl) = (d.len().next_multiple_of(4096), sc.len().next_multiple_of(4096));
                let mut big = PageVec::<u8>::zeroed(copies * dl);
                let mut bigs = PageVec::<u8>::zeroed(copies * sl);
                for c in 0..copies {
                    big[c * dl..c * dl + d.len()].copy_from_slice(&d);
                    bigs[c * sl..c * sl + sc.len()].copy_from_slice(&sc);
                }
                let wb = be.wrap(big.as_ptr(), big.len()).unwrap();
                let sbuf = be.wrap(bigs.as_ptr(), bigs.len()).unwrap();
                let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
                let st = &mut *st;
                assert!(be.ensure_staging(st, 16 * n_in * 4, 16 * n_out * 4));
                let wt = |c: usize| MvWeight {
                    fmt,
                    n_out,
                    n_in,
                    data: wb.id,
                    data_off: (wb.offset_bytes + c * dl) as u64,
                    scales: sbuf.id,
                    scales_off: (sbuf.offset_bytes + c * sl) as u64,
                    offs: wb.id,
                    offs_off: 0,
                    gpr: match fmt {
                        MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                        MvFmt::Bf16 => (n_in * 2) as u32,
                        _ => 0,
                    },
                    gk: 0,
                };
                let reps = 16;
                let best = |enc: &dyn Fn(&FastEnc, usize)| {
                    let mut b = f64::MAX;
                    for _ in 0..4 {
                        b = b.min(timed(&be, |e| {
                            for r in 0..reps {
                                enc(e, r % copies);
                            }
                        }));
                    }
                    b / reps as f64 * 1e6
                };
                let (nr, ks) = mv_variant(fmt, n_in);
                let pipe = be.mv_pipe(fmt, nr, ks).unwrap();
                let one = best(&|e, c| encode_mv(e, pipe, nr, ks, &wt(c), None, (st.x, 0), (st.y, 0), MvMode::Store, (st.y, 0)));
                let pair = best(&|e, c| {
                    encode_mv(
                        e,
                        pipe,
                        nr,
                        ks,
                        &wt(c),
                        Some(&wt((c + 1) % copies)),
                        (st.x, 0),
                        (st.y, 0),
                        MvMode::SiluPair,
                        (st.y, 0),
                    )
                });
                let mut line = format!("{:>5} {n_out}x{n_in}: t1 {one:.0}us (pair {pair:.0})", fmt.name());
                for ntok in [1, 2, 4, 8, 12, 16] {
                    let tt = if ntok <= 8 { 8 } else { 16 };
                    let fp = be.fv_pipe(&wt(0), tt).unwrap();
                    let t = best(&|e, c| {
                        encode_fv(
                            e,
                            fp,
                            &wt(c),
                            None,
                            MvMode::Store,
                            ntok,
                            (st.x, 0),
                            (st.y, 0),
                            (st.y, 0),
                            n_in,
                            n_out,
                        )
                    });
                    let tp = best(&|e, c| {
                        encode_fv(
                            e,
                            fp,
                            &wt(c),
                            Some(&wt((c + 1) % copies)),
                            MvMode::SiluPair,
                            ntok,
                            (st.x, 0),
                            (st.y, 0),
                            (st.y, 0),
                            n_in,
                            n_out,
                        )
                    });
                    let _ = write!(line, " | t{ntok} {t:.0}us (pair {tp:.0})");
                }
                println!("{line}");
            }
        }
    }

    /// Multi-token matvec times against the one-token kernel's, by format, shape and token count,
    /// over a ring of copies of the matrix larger than the caches, one dispatch after the other
    /// (`cargo test --release --lib decode_mvk_bench -- --ignored --nocapture`;
    /// `OXINFER_MVK_FMTS=Q4_K,NVFP4,q4a,..` (`q4a`: oxinfer Q4 with MLX affine offsets, `q4g8` one
    /// offset per 256 values),
    /// `OXINFER_MVK_SHAPES=4096x4096,..`, `OXINFER_MVK_T=1,2,4,8`, `OXINFER_MVK_KS=n`; with
    /// `OXINFER_MVK_ALL=1` every variant, see `vars`).
    #[test]
    #[ignore]
    fn decode_mvk_bench() {
        let be = MetalBackend::new().unwrap();
        let f = Fns::new(&be);
        mma_chains(&be);
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
        let fmts = env("OXINFER_MVK_FMTS", "Q4_K,Q5_K,Q6_K,Q8_0,Q4_0,q4a,q4,q8,bf,IQ3_XXS");
        let shapes: Vec<(usize, usize)> = env("OXINFER_MVK_SHAPES", "4096x4096,12288x4096,4096x12288")
            .split(',')
            .map(|s| {
                let (a, b) = s.split_once('x').unwrap();
                (a.parse().unwrap(), b.parse().unwrap())
            })
            .collect();
        let toks: Vec<usize> = env("OXINFER_MVK_T", "1,2,4,8").split(',').map(|v| v.parse().unwrap()).collect();
        // (rows, kind): every variant with OXINFER_MVK_ALL (`OXINFER_MVK_NR=1,2,4`,
        // `OXINFER_MVK_H=0,1,2`, see MvkKind), else the plans' (0).
        let vars: Vec<(usize, MvkKind, MvkGeo)> = if std::env::var_os("OXINFER_MVK_ALL").is_some() {
            let hs: Vec<MvkKind> = env("OXINFER_MVK_H", "0,1,2,3,6,7,8")
                .split(',')
                .map(|v| MvkKind::ALL[v.parse::<usize>().unwrap().min(8)])
                .collect();
            let gs = mvk_bench_list("OXINFER_MVK_GS", "1");
            env("OXINFER_MVK_NR", "1,2,4")
                .split(',')
                .flat_map(|v| hs.iter().map(move |&h| (v.parse().unwrap(), h)))
                .flat_map(|(nr, h)| gs.iter().map(move |&g| (nr, h, MvkGeo { g, c: 1 })))
                // (NVFP4's matrix kernels: lanes' sums of a whole SIMD-group or two halves.)
                .flat_map(|(nr, h, g)| (1..=1 + 3 * (h == MvkKind::Mma) as usize).map(move |c| (nr, h, MvkGeo { c, ..g })))
                .collect()
        } else {
            vec![(0, MvkKind::Float, MvkGeo::ONE)]
        };
        let mut seed = 9u64;
        for name in fmts.split(',') {
            let (fmt, gk) = match name {
                "bf" => (MvFmt::Bf16, 0),
                "q8" => (MvFmt::Q8, 0),
                "q4" => (MvFmt::Q4, 0),
                "q4a" => (MvFmt::Q4, 2),
                // (An offset per 256 values: the INT4 folder's groups.)
                "q4g8" => (MvFmt::Q4, 8),
                "NVFP4" => (MvFmt::Gguf(GgmlType::NVFP4), 0),
                k => (MvFmt::Gguf(GGUF_GPU_TYPES.iter().copied().find(|t| t.name() == k).unwrap()), 0),
            };
            for &(n_out, n_in) in &shapes {
                let (d, sc, _) = matrix(fmt, n_out, n_in, &mut seed);
                let gpr_aff = if gk != 0 { n_in / 32 / gk as usize } else { 0 };
                let ob: Vec<u8> = (0..n_out * gpr_aff.max(1))
                    .flat_map(|_| (((lcg(&mut seed) * 0.3).to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                let copies = (512usize << 20).div_ceil(d.len()).clamp(1, 64);
                let (dl, sl, ol) = (
                    d.len().next_multiple_of(4096),
                    sc.len().next_multiple_of(4096),
                    ob.len().next_multiple_of(4096),
                );
                let mut big = PageVec::<u8>::zeroed(copies * dl);
                let mut bigs = PageVec::<u8>::zeroed(copies * sl);
                let mut bigo = PageVec::<u8>::zeroed(copies * ol);
                for c in 0..copies {
                    big[c * dl..c * dl + d.len()].copy_from_slice(&d);
                    bigs[c * sl..c * sl + sc.len()].copy_from_slice(&sc);
                    bigo[c * ol..c * ol + ob.len()].copy_from_slice(&ob);
                }
                let wb = be.wrap(big.as_ptr(), big.len()).unwrap();
                let sbuf = be.wrap(bigs.as_ptr(), bigs.len()).unwrap();
                let obuf = be.wrap(bigo.as_ptr(), bigo.len()).unwrap();
                let wt = |c: usize| MvWeight {
                    fmt,
                    n_out,
                    n_in,
                    data: wb.id,
                    data_off: (wb.offset_bytes + c * dl) as u64,
                    scales: sbuf.id,
                    scales_off: (sbuf.offset_bytes + c * sl) as u64,
                    offs: obuf.id,
                    offs_off: (obuf.offset_bytes + c * ol) as u64,
                    gpr: match fmt {
                        MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                        MvFmt::Bf16 => (n_in * 2) as u32,
                        _ => gpr_aff as u32,
                    },
                    gk,
                };
                let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
                let st = &mut *st;
                assert!(be.ensure_staging(st, 16 * n_in * 4, 16 * n_out * 4));
                let reps = 32;
                let best = |enc: &dyn Fn(&FastEnc, usize)| {
                    let mut b = f64::MAX;
                    for _ in 0..4 {
                        b = b.min(timed(&be, |e| {
                            for r in 0..reps {
                                enc(e, r % copies);
                            }
                        }));
                    }
                    b / reps as f64 * 1e6
                };
                let (nr1, ks) = mv_variant(fmt, n_in);
                // `OXINFER_MVK_KS=n`: that many SIMD-groups a row (Inkling's matvecs take 1 below
                // 4096 values a row).
                let ks = std::env::var("OXINFER_MVK_KS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|_| fmt.specialized())
                    .unwrap_or(ks);
                let pipe1 = be.mv_pipe(fmt, nr1, ks).unwrap();
                let one = best(&|e, c| encode_mv(e, pipe1, nr1, ks, &wt(c), None, (st.x, 0), (st.y, 0), MvMode::Store, (st.y, 0)));
                let gbs = (d.len() + sc.len().min(d.len())) as f64 / one / 1e3;
                let mut line = format!("{name:>7} {n_out}x{n_in} ks {ks}: one {one:.1}us ({gbs:.0} GB/s)");
                for &t in &toks {
                    let tt = *MVK_CLASSES.iter().find(|&&c| c >= t).unwrap();
                    for &(nr, kind, g) in &vars {
                        let (nr, kind, g) = if nr == 0 {
                            mvk_variant(fmt, n_out, n_in, ks, tt, std::env::var_os("OXINFER_MVK_PAIR").is_some())
                        } else {
                            (nr, kind, g)
                        };
                        // (The reduced-per-token kinds: as many chunks a lane as the row takes.)
                        let g = if kind.per_token() {
                            MvkGeo {
                                c: mvk_lane_chunks(fmt, n_in, ks),
                                ..g
                            }
                        } else {
                            g
                        };
                        if !g.valid(nr, ks, tt, kind) || !kind.ok(fmt) {
                            continue;
                        }
                        let Some(pipe) = be.mvk_pipe(fmt, nr, ks, tt, kind, g) else {
                            continue;
                        };
                        // `OXINFER_MVK_PAIR=1`: SiLU pairs (the next copy as the second matrix).
                        let pair = std::env::var_os("OXINFER_MVK_PAIR").is_some();
                        let us = best(&|e, c| {
                            let w2 = wt((c + 1) % copies);
                            encode_mvk(
                                e,
                                (
                                    pipe,
                                    nr * if kind == MvkKind::Mma { 1 } else { g.g },
                                    32 * ks * g.g * if kind == MvkKind::Mma { 1 + pair as usize } else { 1 },
                                ),
                                &wt(c),
                                pair.then_some(&w2),
                                if pair { MvMode::SiluPair } else { MvMode::Store },
                                t,
                                (st.x, 0),
                                (st.y, 0),
                                (st.y, 0),
                                // `OXINFER_MVK_SX0=1`: every token on the same x row.
                                if std::env::var_os("OXINFER_MVK_SX0").is_some() { 0 } else { n_in },
                                n_out,
                            )
                        });
                        let _ = write!(line, " | t{t} nr{nr}{}{} {us:.1} ({:.2}x)", kind.suffix(), g.suffix(), us / one);
                    }
                    // The fast verification matmul of the same step (fast plans), if the format has one.
                    if t <= MVK_TOKENS[MVK_TOKENS.len() - 1]
                        && let Some(fp) = be.fv_pipe(&wt(0), *MVK_TOKENS.iter().find(|&&c| c >= t).unwrap())
                    {
                        let us = best(&|e, c| {
                            // (A pair as `OXINFER_MVK_PAIR` asks, as the exact kernels' above.)
                            let pair = std::env::var_os("OXINFER_MVK_PAIR").is_some();
                            let w2 = wt((c + 1) % copies);
                            let mode = if pair { MvMode::SiluPair } else { MvMode::Store };
                            encode_fv(
                                e,
                                fp,
                                &wt(c),
                                pair.then_some(&w2),
                                mode,
                                t,
                                (st.x, 0),
                                (st.y, 0),
                                (st.y, 0),
                                n_in,
                                n_out,
                            )
                        });
                        let _ = write!(line, " | t{t} fv {us:.1} ({:.2}x)", us / one);
                    }
                }
                println!("{line}");
                for b in [wb.id, sbuf.id, obuf.id] {
                    unsafe { (f.void)(b, f.s_release) };
                }
            }
        }
    }

    /// Kernel throughput over copies of a matrix too large for the caches, and agreement with the
    /// CPU kernels. `OXINFER_MV_FMTS=Q4_K,NVFP4,q8,...` and `OXINFER_MV_SHAPES=4096x4096,...` pick cases.
    #[test]
    #[ignore]
    fn decode_mv_bench() {
        let be = MetalBackend::new().unwrap();
        let fmts_env = std::env::var("OXINFER_MV_FMTS").unwrap_or("bf,q8,q4,Q4_0,Q8_0,Q4_K,Q5_K,Q6_K,F16,Q3_K".into());
        let shapes_env = std::env::var("OXINFER_MV_SHAPES").unwrap_or("2048x2048,512x2048,8192x2048,2048x8192,128256x2048".into());
        let shapes: Vec<(usize, usize)> = shapes_env
            .split(',')
            .map(|s| {
                let (a, b) = s.split_once('x').unwrap();
                (a.parse().unwrap(), b.parse().unwrap())
            })
            .collect();
        let mut seed = 7u64;
        for f in fmts_env.split(',') {
            let fmt = match f {
                "bf" => MvFmt::Bf16,
                "q8" => MvFmt::Q8,
                "q4" => MvFmt::Q4,
                "NVFP4" => MvFmt::Gguf(GgmlType::NVFP4),
                k => MvFmt::Gguf(GGUF_GPU_TYPES.iter().copied().find(|t| t.name() == k).unwrap()),
            };
            for &(n_out, n_in) in &shapes {
                let nref = n_out.min(2048);
                let (data, scales, deq) = matrix_reference(fmt, n_out, n_in, nref, &mut seed);
                let copies = (768usize << 20).div_ceil(data.len()).clamp(1, 64);
                let dlen = data.len().next_multiple_of(4096);
                let slen = scales.len().next_multiple_of(4096);
                let mut big = PageVec::<u8>::zeroed(copies * dlen);
                let mut bigs = PageVec::<u8>::zeroed(copies * slen);
                for c in 0..copies {
                    big[c * dlen..c * dlen + data.len()].copy_from_slice(&data);
                    bigs[c * slen..c * slen + scales.len()].copy_from_slice(&scales);
                }
                let x: Vec<f32> = (0..n_in).map(|_| lcg(&mut seed) * 2.0).collect();
                // Exact reference (f64 over dequantized rows) for the first rows of copy 0.
                let yr: Vec<f32> = (0..nref)
                    .map(|r| {
                        deq[r * n_in..(r + 1) * n_in]
                            .iter()
                            .zip(&x)
                            .map(|(&a, &b)| a as f64 * b as f64)
                            .sum::<f64>() as f32
                    })
                    .collect();
                let wb = be.wrap(big.as_ptr(), big.len()).unwrap();
                let sbuf = be.wrap(bigs.as_ptr(), bigs.len()).unwrap();
                let mut st = be.staging.lock().unwrap_or_else(|p| p.into_inner());
                let st = &mut *st;
                assert!(be.ensure_staging(st, n_in * 4, n_out * 4));
                unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), be.contents(st.x) as *mut f32, n_in) };
                let reps = 64;
                let mut line = format!("{:>6} {n_out:>6}x{n_in:<5}", fmt.name());
                for &(nr, ks) in MV_VARIANTS.iter().chain(&mv_short(fmt, n_in)) {
                    let suffix = std::env::var("OXINFER_MV_SUFFIX").unwrap_or_default();
                    let Some(pipe) = (if suffix.is_empty() {
                        be.mv_pipe(fmt, nr, ks)
                    } else {
                        be.named_pipeline(&format!("mv_{}_{nr}_{ks}{suffix}", fmt.name()))
                    }) else {
                        continue;
                    };
                    if !fmt.specialized() && (nr, ks) != (2, 4) && nr < 8 {
                        continue;
                    }
                    let wt = |c: usize| MvWeight {
                        fmt,
                        n_out,
                        n_in,
                        data: wb.id,
                        data_off: (wb.offset_bytes + c * dlen) as u64,
                        scales: sbuf.id,
                        scales_off: (sbuf.offset_bytes + c * slen) as u64,
                        offs: wb.id,
                        offs_off: 0,
                        gpr: match fmt {
                            MvFmt::Gguf(k) => k.row_bytes(n_in) as u32,
                            MvFmt::Bf16 => (n_in * 2) as u32,
                            _ => 0,
                        },
                        gk: 0,
                    };
                    let mut best = f64::MAX;
                    let barrier = std::env::var_os("OXINFER_MV_BARRIER").is_some();
                    // Warm up (the GPU clocks down when idle).
                    let t_warm = std::time::Instant::now();
                    while t_warm.elapsed().as_millis() < 150 {
                        timed(&be, |e| {
                            for r in 0..reps {
                                encode_mv(
                                    e,
                                    pipe,
                                    nr,
                                    ks,
                                    &wt((r + 1) % copies),
                                    None,
                                    (st.x, 0),
                                    (st.y, 0),
                                    MvMode::Store,
                                    (st.x, 0),
                                );
                            }
                        });
                    }
                    // OXINFER_MV_PAIR=1: SiLU pairs of two copies (gate / up) instead.
                    let pair = std::env::var_os("OXINFER_MV_PAIR").is_some();
                    for _ in 0..5 {
                        best = best.min(timed(&be, |e| {
                            for r in 0..reps {
                                let w2 = wt((r + 2) % copies);
                                encode_mv(
                                    e,
                                    pipe,
                                    nr,
                                    ks,
                                    &wt((r + 1) % copies),
                                    pair.then_some(&w2),
                                    (st.x, 0),
                                    (st.y, 0),
                                    if pair { MvMode::SiluPair } else { MvMode::Store },
                                    (st.x, 0),
                                );
                                if barrier {
                                    e.barrier();
                                }
                            }
                        }));
                    }
                    let y = unsafe { std::slice::from_raw_parts(be.contents(st.y) as *const f32, n_out) };
                    let (mut e, mut m) = (0f32, 0f32);
                    for (a, b) in y[..nref].iter().zip(&yr) {
                        e = e.max((a - b).abs());
                        m = m.max(b.abs());
                    }
                    let gbs = ((1 + pair as usize) * reps * data.len()) as f64 / best / 1e9;
                    let e = if pair { 0.0 } else { e };
                    let _ = write!(
                        line,
                        " {nr}x{ks}:{gbs:>4.0}/{:.1}us{}",
                        best / reps as f64 * 1e6,
                        if e / m > 2e-5 {
                            format!("(ERR {:.1e})", e / m)
                        } else {
                            String::new()
                        }
                    );
                }
                println!("{line}");
                // SAFETY: the timed command buffers have completed. Release
                // both views before their backing allocations are dropped.
                let f = Fns::new(&be);
                for id in [wb.id, sbuf.id] {
                    unsafe { (f.void)(id, f.s_release) };
                }
            }
        }
    }

    /// The MoE expert kernels of one token (`mvx_<fmt>_pair` / `_sum`, and DeepSeek V4.1's
    /// [`MetalBackend::expert_pipe`]) at DeepSeek V4.1 Flash's shapes (or `OXINFER_XB_SHAPE`'s):
    /// 6 of `OXINFER_XB_NE` (default 48, at most 128) experts a "layer", 43 layers a command buffer
    /// (each its own experts, so the weights come from memory), gate / up `[2304, 5120]` and down
    /// `[5120, 2304]` of each format of `OXINFER_XB_FMTS`. GPU time of the pair dispatches, the
    /// sum dispatches, and both (a barrier between), and the outputs' largest difference from the
    /// CPU reference (one layer).
    #[test]
    #[ignore]
    fn decode_experts_bench() {
        use crate::ggml::random_blocks;
        let be = MetalBackend::new().unwrap();
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
        // (`OXINFER_XB_SHAPE=h,inter,k`: other shapes, e.g. Qwen4-35B-A3B's 2048,512,8.)
        let shape: Vec<usize> = env("OXINFER_XB_SHAPE", "5120,2304,6")
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect();
        let (h, inter, k, layers) = (shape[0], shape[1], shape[2], 43usize);
        let ne: usize = env("OXINFER_XB_NE", "48").parse().unwrap();
        let mut seed = 5u64;
        for fname in env("OXINFER_XB_FMTS", "IQ1_S,IQ1_M,IQ2_XXS,IQ2_S").split(',') {
            // (MXFP4 has `expert_pipe`'s kernels only.)
            let kinds = GGUF_GPU_TYPES.iter().chain(&[GgmlType::MXFP4]);
            let kind = kinds.copied().find(|t| t.name() == fname).unwrap();
            let fmt = MvFmt::Gguf(kind);
            let (gb, db) = (kind.row_bytes(h) * inter, kind.row_bytes(inter) * h);
            let sizes = [gb, gb, db];
            let stride = |j: usize| sizes[j].next_multiple_of(4096);
            let per = stride(0) + stride(1) + stride(2);
            let mut mem = PageVec::<u8>::zeroed(ne * per);
            let at = |e: usize, j: usize| e * per + (0..j).map(stride).sum::<usize>();
            for e in 0..ne {
                for (j, &sz) in sizes.iter().enumerate() {
                    let v = random_blocks(kind, sz / kind.type_size(), &mut seed);
                    mem[at(e, j)..at(e, j) + sz].copy_from_slice(&v);
                }
            }
            let wb = be.wrap(mem.as_ptr(), mem.len()).unwrap();
            let base = be.buffer_gpu_address(wb.id) + wb.offset_bytes as u64;
            // The three tables (gate, up, down) of EPX entries.
            let mut tabs = PageVec::<u64>::zeroed(3 * 512);
            for j in 0..3 {
                for e in 0..ne {
                    for q in 0..4 {
                        tabs[j * 512 + e * 4 + q] = base + at(e, j) as u64;
                    }
                }
            }
            let tb = be.wrap(tabs.as_ptr() as *const u8, tabs.len() * 8).unwrap();
            // Per layer: k ids, k weights, the clamp limit (`ss` floats).
            let ss = (2 * k + 1).next_multiple_of(16);
            let mut sel = PageVec::<f32>::zeroed(layers * ss);
            for l in 0..layers {
                for s in 0..k {
                    sel[l * ss + s] = f32::from_bits(((l * k + s) % ne) as u32);
                    sel[l * ss + k + s] = 0.3 + 0.1 * s as f32;
                }
                sel[l * ss + 2 * k] = 7.0;
            }
            let sb = be.wrap(sel.as_ptr() as *const u8, sel.len() * 4).unwrap();
            let mut x = PageVec::<f32>::zeroed(h);
            x.iter_mut().for_each(|v| *v = lcg(&mut seed) * 2.0);
            let xb = be.wrap(x.as_ptr() as *const u8, h * 4).unwrap();
            let act = PageVec::<f32>::zeroed(layers * k * inter);
            let ab = be.wrap(act.as_ptr() as *const u8, act.len() * 4).unwrap();
            let y = PageVec::<f32>::zeroed(layers * h);
            let yb = be.wrap(y.as_ptr() as *const u8, y.len() * 4).unwrap();
            // CPU reference of layer 0.
            let deq = |e: usize, j: usize, n_out: usize, n_in: usize| {
                let mut o = vec![0f32; n_out * n_in];
                GgufMatrix::from_bytes(kind, &mem[at(e, j)..at(e, j) + sizes[j]], n_out, n_in)
                    .unwrap()
                    .dequantize_rows(0, n_out, &mut o);
                o
            };
            let mut want_act = vec![0f64; k * inter];
            let mut want_y = vec![0f64; h];
            for s in 0..k {
                let (gm, um, dm) = (deq(s, 0, inter, h), deq(s, 1, inter, h), deq(s, 2, h, inter));
                let l = sel[2 * k] as f64;
                for i in 0..inter {
                    let a: f64 = (0..h).map(|j| gm[i * h + j] as f64 * x[j] as f64).sum();
                    let b: f64 = (0..h).map(|j| um[i * h + j] as f64 * x[j] as f64).sum();
                    let a = a.min(l);
                    want_act[s * inter + i] = a / (1.0 + (-a).exp()) * b.clamp(-l, l);
                }
                for (o, wy) in want_y.iter_mut().enumerate() {
                    *wy += sel[k + s] as f64 * (0..inter).map(|i| dm[o * inter + i] as f64 * want_act[s * inter + i]).sum::<f64>();
                }
            }
            let rel = |got: &[f32], want: &[f64]| {
                let m = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                got.iter().zip(want).fold(0f64, |e, (&g, &w)| e.max((g as f64 - w).abs())) / m
            };
            // Rounds over the variants (the GPU's clock varies with load and heat): the best time
            // of each.
            // `OXINFER_XB_KERNELS`: "mvx" (the generic expert kernels, one row a threadgroup),
            // "new" ([`MetalBackend::expert_pipe`]'s), "sum16" / "pairs" (below), or NAME/ROWS (kernels
            // `NAME_<fmt>_pair` / `_sum` at that many rows a threadgroup of 32 threads).
            let specs: Vec<String> = env("OXINFER_XB_KERNELS", "mvx,new").split(',').map(String::from).collect();
            let rounds: usize = env("OXINFER_XB_ROUNDS", "3").parse().unwrap();
            let mut res = vec![[f64::MAX; 5]; specs.len()];
            for (i, spec) in (0..rounds).flat_map(|_| specs.iter().enumerate()) {
                let mut it = spec.split('/');
                let v = it.next().unwrap();
                let geo: Vec<usize> = it.map(|a| a.parse().unwrap()).collect();
                // "sum16": the pairs of `mvx_<fmt>_pair` with the short sums (`_sum16`, 8 rows
                // of 128 threads), as Qwen4-35B-A3B's plans run them on M3-class GPUs.
                let mut threads = (32, 32);
                let pipes = match (v, &geo[..]) {
                    ("sum16", _) => {
                        threads = (32, 128);
                        be.named_pipeline(&format!("mvx_{fname}_pair"))
                            .zip(be.named_pipeline(&format!("mvx_{fname}_sum16")))
                            .map(|(p, s)| ((p, 1), (s, 8)))
                    }
                    // "pairs": the split pairs (`_pairs`) with the short sums.
                    ("pairs", _) => {
                        threads = (32 * pair_rounds(fmt, h), 128);
                        be.named_pipeline(&format!("mvx_{fname}_pairs"))
                            .zip(be.named_pipeline(&format!("mvx_{fname}_sum16")))
                            .map(|(p, s)| ((p, 1), (s, 8)))
                    }
                    ("new", _) => be.expert_pipe(fmt, false).zip(be.expert_pipe(fmt, true)),
                    (_, &[r]) => be
                        .named_pipeline(&format!("{v}_{fname}_pair"))
                        .zip(be.named_pipeline(&format!("{v}_{fname}_sum")))
                        .map(|(p, s)| ((p, r), (s, r))),
                    _ => be
                        .named_pipeline(&format!("{v}_{fname}_pair"))
                        .zip(be.named_pipeline(&format!("{v}_{fname}_sum")))
                        .map(|(p, s)| ((p, 1), (s, 1))),
                };
                let Some(((pair, rp), (sum, rs))) = pipes else {
                    println!("{v}: no kernels for {fname}");
                    continue;
                };
                let (gp, gs) = (((inter.div_ceil(rp), k), threads.0), ((h.div_ceil(rs), 1), threads.1));
                let enc = |e: &FastEnc, do_pair: bool, do_sum: bool| {
                    e.use_resources(&[wb.id]);
                    for l in 0..layers {
                        let so = sb.offset_bytes + l * ss * 4;
                        if do_pair {
                            let p = MvParams {
                                n_out: inter as u32,
                                n_in: h as u32,
                                mode: MvMode::SiluClampPair as u32,
                                rows_per_tg: 1,
                                gpr: kind.row_bytes(h) as u32,
                                ldy: k as u32,
                                ..Default::default()
                            };
                            e.pipe(pair);
                            e.buf(tb.id, tb.offset_bytes, 0);
                            e.buf(tb.id, tb.offset_bytes + 512 * 8, 1);
                            e.buf(xb.id, xb.offset_bytes, 2);
                            e.buf(ab.id, ab.offset_bytes + l * k * inter * 4, 3);
                            e.bytes(&p, 4);
                            e.buf(sb.id, so, 5);
                            e.dispatch(gp.0, gp.1);
                            e.barrier();
                        }
                        if do_sum {
                            let p = MvParams {
                                n_out: h as u32,
                                n_in: inter as u32,
                                mode: MvMode::Store as u32,
                                rows_per_tg: 1,
                                gpr: kind.row_bytes(inter) as u32,
                                ldy: k as u32,
                                ..Default::default()
                            };
                            e.pipe(sum);
                            e.buf(tb.id, tb.offset_bytes + 2 * 512 * 8, 0);
                            e.buf(tb.id, tb.offset_bytes + 2 * 512 * 8, 1);
                            e.buf(ab.id, ab.offset_bytes + l * k * inter * 4, 2);
                            e.buf(yb.id, yb.offset_bytes + l * h * 4, 3);
                            e.bytes(&p, 4);
                            e.buf(sb.id, so, 5);
                            e.dispatch(gs.0, gs.1);
                            e.barrier();
                        }
                    }
                };
                let best = |do_pair: bool, do_sum: bool| {
                    let t0 = std::time::Instant::now();
                    while t0.elapsed().as_millis() < 50 {
                        timed_conc(&be, |e| enc(e, do_pair, do_sum));
                    }
                    (0..5)
                        .map(|_| timed_conc(&be, |e| enc(e, do_pair, do_sum)))
                        .fold(f64::MAX, f64::min)
                };
                let r = &mut res[i];
                r[0] = r[0].min(best(true, false));
                r[1] = r[1].min(best(false, true));
                r[2] = r[2].min(best(true, true));
                (r[3], r[4]) = (rel(&act[..k * inter], &want_act), rel(&y[..h], &want_y));
            }
            for (spec, &[tp, ts, tb2, ep, es]) in specs.iter().zip(&res) {
                let v = spec.split('/').next().unwrap();
                let gbs = |bytes: usize, t: f64| (layers * bytes) as f64 / t / 1e9;
                println!(
                    "{fname:>8} {v:>8}: pair {:6.1} us {:4.0} GB/s (err {ep:.1e}) | sum {:6.1} us {:4.0} GB/s (err {es:.1e}) | both {:6.1} us {:4.0} GB/s",
                    tp / layers as f64 * 1e6,
                    gbs(2 * gb * k, tp),
                    ts / layers as f64 * 1e6,
                    gbs(db * k, ts),
                    tb2 / layers as f64 * 1e6,
                    gbs((2 * gb + db) * k, tb2),
                );
            }
        }
    }

    /// [`timed`] on a concurrent encoder (dispatches ordered by explicit barriers).
    fn timed_conc(be: &MetalBackend, encode: impl Fn(&FastEnc)) -> f64 {
        let f = Fns::new(be);
        let time: unsafe extern "C" fn(Id, Sel) -> f64 = be.o.msg_send();
        unsafe {
            let pool = (be.sels.pool_push)();
            let cb = (f.msg0)(be.queue, f.s_cb);
            let enc = (f.enc_type)(cb, f.s_enc_type, 1);
            encode(&FastEnc::new(enc, &f));
            (f.void)(enc, f.s_end);
            (f.void)(cb, f.s_commit);
            (f.void)(cb, f.s_wait);
            let g = time(cb, be.o.sel(c"GPUEndTime")) - time(cb, be.o.sel(c"GPUStartTime"));
            (be.sels.pool_pop)(pool);
            g
        }
    }

    /// `dec_attv_*` (the keys split finely, the chunks merged by the last threadgroup) against
    /// `dec_attn_*` and its combine: the same outputs but for the sums' order, twice in a row
    /// (the counters reset), at the chunkings the plans choose. `OXINFER_AB_ATTV=1` also times
    /// both (GPU us per dispatch, 16 layers' caches attended in turn as in a pass), e.g. with
    /// `OXINFER_AB_SHAPES=16:8:256,16:2:512 OXINFER_AB_N=150,1024,8192`.
    #[test]
    fn dec_attv_matches_attn() {
        let Ok(be) = MetalBackend::new() else { return };
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
        let time = std::env::var_os("OXINFER_AB_ATTV").is_some();
        let mut seed = 11u64;
        let combine = be.named_pipeline("dec_attn_combine").unwrap();
        let shapes = env("OXINFER_AB_SHAPES", "16:8:256,16:2:512,32:8:128,16:2:256");
        let ns = env("OXINFER_AB_N", "1,37,150,700,3000");
        for shape in shapes.split(',') {
            let v: Vec<usize> = shape.split(':').map(|x| x.parse().unwrap()).collect();
            let (nh, nkv, hd) = (v[0], v[1], v[2]);
            let d = hd / 32;
            // (Rows: half, f32, q8.)
            for fmt in [1usize, 0, 2] {
                let (half, q8) = (fmt == 1, fmt == 2);
                let kt = ["", "h_", "q_"][fmt];
                let fit = if fmt > 0 { 64 } else { 16 };
                let grp = [8, 4, 2, 1]
                    .into_iter()
                    .find(|&g| (nh / nkv).is_multiple_of(g) && g * d <= fit && (g < 8 || d <= 2))
                    .unwrap_or(1);
                let narrow = [1, 2].map(|n| (n < grp).then(|| be.named_pipeline(&format!("dec_attn_{kt}{d}_{n}"))).flatten());
                let old = be.named_pipeline(&format!("dec_attn_{kt}{d}_{grp}")).unwrap();
                let av = Attv::new(&be, kt, d, grp, &narrow).expect("dec_attv kernels");
                for n in ns.split(',').map(|x| x.parse::<usize>().unwrap()) {
                    // (None: `dec_attn_*` at this range.)
                    let Some(ch) = av.choose(grp, n, false, nh) else { continue };
                    let layers = if time { 16 } else { 1 };
                    let rnd = |len: usize, amp: f32, seed: &mut u64| {
                        let mut v = PageVec::<f32>::zeroed(len);
                        v.iter_mut().for_each(|x| *x = lcg(seed) * amp);
                        v
                    };
                    // Half caches as f16 bits, two to a float.
                    let pack = |c: &PageVec<f32>| {
                        let h: Vec<u16> = c.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
                        let mut o = PageVec::<f32>::zeroed(c.len().div_ceil(2));
                        for (i, w) in o.iter_mut().enumerate() {
                            let lo = h[2 * i] as u32;
                            let hi = h.get(2 * i + 1).copied().unwrap_or(0) as u32;
                            *w = f32::from_bits(lo | hi << 16);
                        }
                        o
                    };
                    let q = rnd(nh * hd, 4.0, &mut seed);
                    // q8 caches as their rows' bytes, four to a float.
                    let pack_q8 = |c: &PageVec<f32>| {
                        let mut b = vec![0u8; c.len() / hd * crate::kv_q8::row_bytes(hd)];
                        crate::kv_q8::quant_rows(&mut b, c, hd);
                        let mut o = PageVec::<f32>::zeroed(b.len() / 4);
                        for (w, c) in o.iter_mut().zip(b.as_chunks::<4>().0) {
                            *w = f32::from_bits(u32::from_le_bytes(*c));
                        }
                        o
                    };
                    let caches: Vec<(PageVec<f32>, PageVec<f32>)> = (0..layers)
                        .map(|_| {
                            let (k, v) = (rnd(n * nkv * hd, 4.0, &mut seed), rnd(n * nkv * hd, 2.0, &mut seed));
                            if half {
                                (pack(&k), pack(&v))
                            } else if q8 {
                                (pack_q8(&k), pack_q8(&v))
                            } else {
                                (k, v)
                            }
                        })
                        .collect();
                    let w32 = |v: &PageVec<f32>| be.wrap(v.as_ptr() as *const u8, v.len() * 4).unwrap();
                    let wq = w32(&q);
                    let wc: Vec<_> = caches.iter().map(|(k, v)| (w32(k), w32(v))).collect();
                    let pfl = nh * ATTN_MAX_SPLIT * (hd + 2);
                    let part = PageVec::<f32>::zeroed(pfl + ATTV_CNT);
                    let wp = w32(&part);
                    let outs: Vec<PageVec<f32>> = (0..2).map(|_| PageVec::<f32>::zeroed(nh * hd)).collect();
                    let wo: Vec<_> = outs.iter().map(&w32).collect();
                    let chunk = n.div_ceil(ATTN_MAX_SPLIT).next_multiple_of(256).max(256);
                    let p0 = AttnParams {
                        nh: nh as u32,
                        nkv: nkv as u32,
                        len: n as u32,
                        lo: 0,
                        scale: 1.0 / (hd as f32).sqrt(),
                        has_gate: 0,
                        g_stride: 0,
                        g_off: 0,
                        nsplit: n.div_ceil(chunk) as u32,
                        chunk: chunk as u32,
                        _p: [0; 2],
                    };
                    let enc = |e: &FastEnc, which: usize, li: usize| {
                        let (k, v) = &wc[li];
                        let mut p = p0;
                        let (pipe, g) = if which == 0 {
                            attn_narrow(old, grp, &narrow, n)
                        } else {
                            let (pp, g, chunk, ns) = ch;
                            p.chunk = chunk as u32;
                            p.nsplit = ns as u32;
                            e.buf(wp.id, wp.offset_bytes + pfl * 4, 7);
                            (pp, g)
                        };
                        e.pipe(pipe);
                        e.buf(wq.id, wq.offset_bytes, 0);
                        e.buf(k.id, k.offset_bytes, 1);
                        e.buf(v.id, v.offset_bytes, 2);
                        e.buf(wo[which].id, wo[which].offset_bytes, 3);
                        e.buf(wq.id, wq.offset_bytes, 4);
                        e.bytes(&p, 5);
                        e.buf(wp.id, wp.offset_bytes, 6);
                        e.dispatch((nh / g, p.nsplit as usize), 256);
                        e.barrier();
                        if which == 0 && p.nsplit > 1 {
                            e.pipe(combine);
                            e.buf(wp.id, wp.offset_bytes, 0);
                            e.buf(wo[0].id, wo[0].offset_bytes, 1);
                            e.buf(wq.id, wq.offset_bytes, 2);
                            e.bytes(&p, 3);
                            e.bytes(&(hd as u32), 4);
                            e.dispatch((nh, 1), e.fit(256, 32));
                            e.barrier();
                        }
                    };
                    let mut line = format!("{nh}x{hd} kv {nkv} {kt}n={n}");
                    for rep in 0..2 {
                        for which in 0..2 {
                            timed_conc(&be, |e| enc(e, which, 0));
                        }
                        let (mut dd, mut m) = (0f32, 0f32);
                        for (x, y) in outs[0].iter().zip(outs[1].iter()) {
                            dd = dd.max((x - y).abs());
                            m = m.max(x.abs());
                        }
                        assert!(m > 0.0 && dd <= 1e-5 * m.max(1.0), "{line} run {rep}: max diff {dd} of {m}");
                        assert!(part[pfl..].iter().all(|&c| c.to_bits() == 0), "{line}: counters left set");
                        let _ = write!(line, " d {:.1e}", dd / m);
                    }
                    if time {
                        let (_, g, chunk, ns) = ch;
                        let _ = write!(line, " [attv grp {g} chunk {chunk} x{ns}]");
                        for which in 0..2 {
                            let mut best = f64::MAX;
                            for _ in 0..6 {
                                best = best.min(timed_conc(&be, |e| (0..layers).for_each(|li| enc(e, which, li))) / layers as f64);
                            }
                            let _ = write!(line, " {}: {:.1} us", ["attn", "attv"][which], best * 1e6);
                        }
                    }
                    println!("{line}");
                }
            }
        }
    }

    /// A one-token step's attention fused with its RoPE (`dec_attvr_*`, `dec_attnr_*`) against
    /// the unfused kernels a multi-token plan's token at the same position runs (`dec_qk_rope*`,
    /// then `dec_attv_*` or `dec_attn_*` and its combine): the same bits (outputs, roped
    /// queries, the new key and value rows), at every length and window the plans split
    /// otherwise (across 256, 512, 1024 and 2048 keys, and windows of 512, 1024 and 4096), with
    /// the cache's rows from the token's position on as a buffer from the pool may hold them
    /// (NaNs: the fused kernels must not read the token's row from the cache).
    #[test]
    fn dec_attn_rope_matches_unfused() {
        let Ok(be) = MetalBackend::new() else { return };
        let mut seed = 23u64;
        let combine = be.named_pipeline("dec_attn_combine").unwrap();
        // (len, window): positions len - 1 attending to len keys, or the window's.
        let mut cases: Vec<(usize, usize)> = [1, 37, 255, 256, 257, 300, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 3000]
            .into_iter()
            .map(|n| (n, 0))
            .collect();
        cases.extend([(700, 512), (1500, 1024), (5000, 4096), (513, 512), (1025, 1024)]);
        // Gemma 3 1B / 4B / 12B's heads, Qwen3 8B's, a head of 512 (Gemma 4's global layers).
        for (nh, nkv, hd) in [
            (4usize, 1usize, 256usize),
            (8, 4, 256),
            (16, 8, 256),
            (2, 1, 256),
            (32, 8, 128),
            (8, 1, 128),
            (2, 1, 512),
        ] {
            let d = hd / 32;
            // (Rows: f32, half, q8.)
            for fmt in 0..3 {
                let (half, q8) = (fmt == 1, fmt == 2);
                let kt = ["", "h_", "q_"][fmt];
                let fit = if fmt > 0 { 64 } else { 16 };
                let grp = [8, 4, 2, 1]
                    .into_iter()
                    .find(|&g| (nh / nkv).is_multiple_of(g) && g * d <= fit && (g < 8 || d <= 2))
                    .unwrap_or(1);
                let pipe = |s: &str, n: usize| be.named_pipeline(&format!("{s}_{kt}{d}_{n}"));
                let narrow = [1, 2].map(|n| (n < grp).then(|| pipe("dec_attn", n)).flatten());
                let narrow_r = [1, 2].map(|n| (n < grp).then(|| pipe("dec_attnr", n)).flatten());
                let (old, old_r) = (pipe("dec_attn", grp).unwrap(), pipe("dec_attnr", grp).unwrap());
                let mut av = Attv::new(&be, kt, d, grp, &narrow);
                let av_r = av.as_mut().and_then(|a| a.with_rope(&be, kt, d, grp));
                let qk = be.named_pipeline(["dec_qk_rope", "dec_qk_rope_h", "dec_qk_rope_q"][fmt]).unwrap();
                for &(len, window) in &cases {
                    let pos = len - 1;
                    let lo = if window > 0 { len.saturating_sub(window) } else { 0 };
                    let n = len - lo;
                    let rows = (len + 1).next_multiple_of(256) + 256;
                    let rnd = |n: usize, amp: f32, seed: &mut u64| {
                        let mut v = PageVec::<f32>::zeroed(n);
                        v.iter_mut().for_each(|x| *x = lcg(seed) * amp);
                        v
                    };
                    let row = nkv * hd;
                    // The caches: random rows before the token's position, NaNs from it on (f16
                    // bits two to a float in half caches; q8 rows' bytes four to a float, NaN
                    // scales).
                    let cache = |amp: f32, seed: &mut u64| {
                        let v: Vec<f32> = (0..rows * row)
                            .map(|i| if i < pos * row { lcg(seed) * amp } else { f32::NAN })
                            .collect();
                        let rb = crate::kv_q8::row_bytes(hd);
                        let mut o = PageVec::<f32>::zeroed(match fmt {
                            1 => (rows * row).div_ceil(2),
                            2 => rows * nkv * rb / 4,
                            _ => rows * row,
                        });
                        if q8 {
                            let mut b = vec![0xffu8; rows * nkv * rb];
                            crate::kv_q8::quant_rows(&mut b[..pos * nkv * rb], &v[..pos * row], hd);
                            for (w, c) in o.iter_mut().zip(b.as_chunks::<4>().0) {
                                *w = f32::from_bits(u32::from_le_bytes(*c));
                            }
                        } else if half {
                            for (i, w) in o.iter_mut().enumerate() {
                                let b = |x: f32| half::f16::from_f32(x).to_bits() as u32;
                                *w = f32::from_bits(b(v[2 * i]) | b(v[2 * i + 1]) << 16);
                            }
                        } else {
                            o.copy_from_slice(&v);
                        }
                        o
                    };
                    let (kc, vc) = (cache(4.0, &mut seed), cache(2.0, &mut seed));
                    let caches: Vec<(PageVec<f32>, PageVec<f32>)> = (0..2)
                        .map(|_| {
                            let mut k = PageVec::<f32>::zeroed(kc.len());
                            let mut v = PageVec::<f32>::zeroed(vc.len());
                            k.copy_from_slice(&kc);
                            v.copy_from_slice(&vc);
                            (k, v)
                        })
                        .collect();
                    let qkv = rnd((nh + 2 * nkv) * hd, 3.0, &mut seed);
                    let norms = rnd(2 * hd, 0.5, &mut seed);
                    let half_rot = hd / 4;
                    let cs: Vec<f32> = (0..half_rot)
                        .map(|j| (pos as f32 * 0.37f32.powi(j as i32)).cos())
                        .chain((0..half_rot).map(|j| (pos as f32 * 0.37f32.powi(j as i32)).sin()))
                        .collect();
                    let outs: Vec<PageVec<f32>> = (0..4).map(|_| PageVec::<f32>::zeroed(nh * hd)).collect();
                    let pfl = nh * ATTN_MAX_SPLIT * (hd + 2);
                    let part = PageVec::<f32>::zeroed(pfl + ATTV_CNT);
                    let w32 = |v: &PageVec<f32>| be.wrap(v.as_ptr() as *const u8, v.len() * 4).unwrap();
                    let (wqkv, wn, wp) = (w32(&qkv), w32(&norms), w32(&part));
                    let wo: Vec<_> = outs.iter().map(&w32).collect();
                    let wc: Vec<_> = caches.iter().map(|(k, v)| (w32(k), w32(v))).collect();
                    let qp = QkParams {
                        nh: nh as u32,
                        nkv: nkv as u32,
                        hd: hd as u32,
                        half_rot: half_rot as u32,
                        q_stride: hd as u32,
                        k_off: (nh * hd) as u32,
                        v_off: ((nh + nkv) * hd) as u32,
                        pos: pos as u32,
                        interleaved: 0,
                        has_qn: 1,
                        has_kn: 1,
                        eps: 1e-6,
                        v_norm: 1,
                        v_from_k: 0,
                        _p: [0; 2],
                    };
                    let chunk = n.div_ceil(ATTN_MAX_SPLIT).next_multiple_of(256).max(256);
                    let p = AttnParams {
                        nh: nh as u32,
                        nkv: nkv as u32,
                        len: len as u32,
                        lo: lo as u32,
                        scale: 1.0 / (hd as f32).sqrt(),
                        has_gate: 0,
                        g_stride: 0,
                        g_off: 0,
                        nsplit: n.div_ceil(chunk) as u32,
                        chunk: chunk as u32,
                        _p: [0; 2],
                    };
                    let line = format!("{nh}x{hd} kv {nkv} {kt}len {len} lo {lo}");
                    // As `encode_one` / `encode_multi` choose them.
                    let ch = av.as_deref().and_then(|a| a.choose(grp, n, false, nh));
                    let ch_r = av_r.and(av.as_deref()).and_then(|a| a.choose(grp, n, true, nh));
                    assert_eq!(ch.is_some(), ch_r.is_some(), "{line}: dec_attv without dec_attvr");
                    let cnt = |e: &FastEnc, at: usize| e.buf(wp.id, wp.offset_bytes + pfl * 4, at);
                    // 0: fused; 1: dec_qk_rope then the attention. (Outputs 0 / 1, roped queries
                    // 2 / 3.)
                    let enc = |e: &FastEnc, which: usize| {
                        let (k, v) = &wc[which];
                        let mut p = p;
                        if which == 1 {
                            e.pipe(qk);
                            e.buf(wqkv.id, wqkv.offset_bytes, 0);
                            e.buf(wo[3].id, wo[3].offset_bytes, 1);
                            e.buf(k.id, k.offset_bytes, 2);
                            e.buf(v.id, v.offset_bytes, 3);
                            e.buf(wn.id, wn.offset_bytes, 4);
                            e.buf(wn.id, wn.offset_bytes + hd * 4, 5);
                            e.bytes(&qp, 6);
                            e.bytes_slice(&cs, 7);
                            e.dispatch((nh + 2 * nkv, 1), hd);
                            e.barrier();
                        }
                        let (pipe, g) = match (which, ch, ch_r) {
                            (0, _, Some((pp, g, chunk, ns))) | (1, Some((pp, g, chunk, ns)), _) => {
                                (p.chunk, p.nsplit) = (chunk as u32, ns as u32);
                                cnt(e, if which == 0 { 12 } else { 7 });
                                (pp, g)
                            }
                            (0, _, None) => attn_narrow(old_r, grp, &narrow_r, n),
                            _ => attn_narrow(old, grp, &narrow, n),
                        };
                        e.pipe(pipe);
                        if which == 0 {
                            e.buf(wqkv.id, wqkv.offset_bytes, 0);
                            e.bytes_slice(&cs, 7);
                            e.bytes(&qp, 8);
                            e.buf(wn.id, wn.offset_bytes, 9);
                            e.buf(wn.id, wn.offset_bytes + hd * 4, 10);
                            e.buf(wo[2].id, wo[2].offset_bytes, 11);
                        } else {
                            e.buf(wo[3].id, wo[3].offset_bytes, 0);
                        }
                        e.buf(k.id, k.offset_bytes, 1);
                        e.buf(v.id, v.offset_bytes, 2);
                        e.buf(wo[which].id, wo[which].offset_bytes, 3);
                        e.buf(wqkv.id, wqkv.offset_bytes, 4);
                        e.bytes(&p, 5);
                        e.buf(wp.id, wp.offset_bytes, 6);
                        e.dispatch((nh / g, p.nsplit as usize), 256);
                        e.barrier();
                        if ch.is_none() && p.nsplit > 1 {
                            e.pipe(combine);
                            e.buf(wp.id, wp.offset_bytes, 0);
                            e.buf(wo[which].id, wo[which].offset_bytes, 1);
                            e.buf(wqkv.id, wqkv.offset_bytes, 2);
                            e.bytes(&p, 3);
                            e.bytes(&(hd as u32), 4);
                            e.dispatch((nh, 1), e.fit(256, 32));
                            e.barrier();
                        }
                    };
                    for which in 0..2 {
                        timed_conc(&be, |e| enc(e, which));
                    }
                    let b = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    let kind = match ch {
                        Some((_, g, c, ns)) => format!("dec_attv grp {g} chunk {c} x{ns}"),
                        None => "dec_attn".into(),
                    };
                    assert!(outs[1].iter().all(|x| x.is_finite()), "{line} ({kind}): unfused output not finite");
                    assert!(b(&outs[2]) == b(&outs[3]), "{line} ({kind}): roped queries differ");
                    assert!(b(&caches[0].0) == b(&caches[1].0), "{line} ({kind}): key caches differ");
                    assert!(b(&caches[0].1) == b(&caches[1].1), "{line} ({kind}): value caches differ");
                    let diff = outs[0]
                        .iter()
                        .zip(outs[1].iter())
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    let first = outs[0].iter().zip(outs[1].iter()).find(|(x, y)| x.to_bits() != y.to_bits());
                    assert!(diff == 0, "{line} ({kind}): {diff} of {} outputs differ, first {first:?}", nh * hd);
                    assert!(part[pfl..].iter().all(|&c| c.to_bits() == 0), "{line}: counters left set");
                }
            }
        }
    }

    /// q8 caches (`gpu_kv=q8`): `dec_qk_rope_q` and `dec_qk_rope_t_q` write the bytes the host's
    /// `kv_q8::quant_rows` makes of the rows the f32 kernels write (a ring's twin row too, the
    /// padding zeros over a pooled buffer's garbage), and the attention kernels over q8 rows
    /// (`dec_attn_q_*`, `pff_q_*`, `pffs_q_*`) give their f32 kernels' bits over f32 rows of the
    /// widened values: one token at the plans' query heads per threadgroup, split over chunks
    /// and not, windows; a prompt chunk's queries over its keys and the earlier ones.
    #[test]
    fn q8_kernels_match_the_host_and_f32_rows() {
        let Ok(be) = MetalBackend::new() else { return };
        let mut seed = 31u64;
        let w32 = |v: &PageVec<f32>| be.wrap(v.as_ptr() as *const u8, v.len() * 4).unwrap();
        let w8 = |v: &PageVec<u8>| be.wrap(v.as_ptr(), v.len()).unwrap();
        let rnd = |n: usize, amp: f32, seed: &mut u64| {
            let mut v = PageVec::<f32>::zeroed(n);
            // (A few larger values: blocks of other scales.)
            v.iter_mut()
                .enumerate()
                .for_each(|(i, x)| *x = lcg(seed) * if i % 97 == 0 { 40.0 } else { amp });
            v
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // The writers: positions 5 (one token) and 5 .. 8 (three), a ring of 4 rows (twins at
        // rows 1 .. 4).
        for hd in [64usize, 128, 256, 512] {
            let (nh, nkv, rows, pos, t) = (4usize, 2usize, 8usize, 5usize, 3usize);
            let rb = crate::kv_q8::row_bytes(hd);
            for multi in [false, true] {
                let tt = if multi { t } else { 1 };
                let qkv = rnd(tt * (nh + 2 * nkv) * hd, 3.0, &mut seed);
                let norms = rnd(2 * hd, 0.5, &mut seed);
                let half_rot = hd / 4;
                let cs: Vec<f32> = (0..tt)
                    .flat_map(|j| {
                        let p = (pos + j) as f32;
                        (0..half_rot)
                            .map(move |i| (p * 0.37f32.powi(i as i32)).cos())
                            .chain((0..half_rot).map(move |i| (p * 0.37f32.powi(i as i32)).sin()))
                    })
                    .collect();
                let mut csb = PageVec::<f32>::zeroed(cs.len());
                csb.copy_from_slice(&cs);
                let (kf, vf) = (PageVec::<f32>::zeroed(rows * nkv * hd), PageVec::<f32>::zeroed(rows * nkv * hd));
                let mut kq = PageVec::<u8>::zeroed(rows * nkv * rb);
                let mut vq = PageVec::<u8>::zeroed(rows * nkv * rb);
                kq.iter_mut().for_each(|b| *b = 0xab);
                vq.iter_mut().for_each(|b| *b = 0xab);
                let qo = PageVec::<f32>::zeroed(tt * nh * hd);
                let (wqkv, wn, wcs, wqo) = (w32(&qkv), w32(&norms), w32(&csb), w32(&qo));
                let (wkf, wvf, wkq, wvq) = (w32(&kf), w32(&vf), w8(&kq), w8(&vq));
                let qp = QkParams {
                    nh: nh as u32,
                    nkv: nkv as u32,
                    hd: hd as u32,
                    half_rot: half_rot as u32,
                    q_stride: hd as u32,
                    k_off: (nh * hd) as u32,
                    v_off: ((nh + nkv) * hd) as u32,
                    pos: pos as u32,
                    interleaved: 0,
                    has_qn: 1,
                    has_kn: 1,
                    eps: 1e-6,
                    v_norm: 1,
                    v_from_k: 0,
                    _p: [0, 4],
                };
                let st = ((nh + 2 * nkv) * hd) as u32;
                for (name, k, v) in [("dec_qk_rope", &wkf, &wvf), ("dec_qk_rope_q", &wkq, &wvq)] {
                    let name = if multi { name.replace("rope", "rope_t") } else { name.to_string() };
                    let pipe = be.named_pipeline(&name).unwrap();
                    timed_conc(&be, |e| {
                        e.pipe(pipe);
                        e.buf(wqkv.id, wqkv.offset_bytes, 0);
                        e.buf(wqo.id, wqo.offset_bytes, 1);
                        e.buf(k.id, k.offset_bytes, 2);
                        e.buf(v.id, v.offset_bytes, 3);
                        e.buf(wn.id, wn.offset_bytes, 4);
                        e.buf(wn.id, wn.offset_bytes + hd * 4, 5);
                        e.bytes(&qp, 6);
                        if multi {
                            e.buf(wcs.id, wcs.offset_bytes, 7);
                            e.bytes(&[st, (nh * hd) as u32, 2 * half_rot as u32, 0u32], 8);
                            e.buf(wqo.id, wqo.offset_bytes, 9);
                            e.buf(wqo.id, wqo.offset_bytes, 10);
                        } else {
                            e.bytes_slice(&cs, 7);
                        }
                        e.dispatch((nh + 2 * nkv, tt), hd);
                    });
                }
                for (f, q, what) in [(&kf, &kq, "keys"), (&vf, &vq, "values")] {
                    for p in pos..pos + tt {
                        // (Position p at row p, and at its twin p - 4 for p >= 4.)
                        for r in [p, p - 4] {
                            let mut want = vec![0u8; nkv * rb];
                            crate::kv_q8::quant_rows(&mut want, &f[p * nkv * hd..(p + 1) * nkv * hd], hd);
                            assert!(
                                q[r * nkv * rb..(r + 1) * nkv * rb] == want[..],
                                "hd {hd} multi {multi}: q8 {what} of position {p} at row {r} are not the host's bytes"
                            );
                        }
                    }
                }
            }
        }
        // One token: `dec_attn_q_*` (the plans' query heads per threadgroup over q8 rows) against
        // `dec_attn_*` over the widened rows.
        let combine = be.named_pipeline("dec_attn_combine").unwrap();
        for (nh, nkv, hd) in [
            (32usize, 8usize, 128usize),
            (16, 2, 64),
            (16, 8, 256),
            (8, 1, 256),
            (4, 1, 512),
            (8, 2, 128),
        ] {
            let d = hd / 32;
            let rep = nh / nkv;
            let pick = |fit: usize| {
                [8, 4, 2, 1]
                    .into_iter()
                    .find(|&g| rep.is_multiple_of(g) && g * d <= fit && (g < 8 || d <= 2))
                    .unwrap_or(1)
            };
            let (gq, gf) = (pick(64), pick(16));
            let rb = crate::kv_q8::row_bytes(hd);
            for (len, window) in [(1usize, 0usize), (37, 0), (300, 0), (1500, 0), (5000, 0), (1500, 512)] {
                let lo = if window > 0 { len - window } else { 0 };
                let n = len - lo;
                let raw = rnd(2 * len * nkv * hd, 3.0, &mut seed);
                let mut qb = PageVec::<u8>::zeroed(2 * len * nkv * rb);
                crate::kv_q8::quant_rows(&mut qb, &raw, hd);
                let wide = crate::kv_q8::dequant_rows(&qb, hd);
                let mut fb = PageVec::<f32>::zeroed(wide.len());
                fb.copy_from_slice(&wide);
                let half = len * nkv;
                let q = rnd(nh * hd, 2.0, &mut seed);
                let outs: Vec<PageVec<f32>> = (0..2).map(|_| PageVec::<f32>::zeroed(nh * hd)).collect();
                let part = PageVec::<f32>::zeroed(nh * ATTN_MAX_SPLIT * (hd + 2));
                let (wq, wp, wf, wb) = (w32(&q), w32(&part), w32(&fb), w8(&qb));
                let wo: Vec<_> = outs.iter().map(&w32).collect();
                let chunk = n.div_ceil(ATTN_MAX_SPLIT).next_multiple_of(256).max(256);
                let p = AttnParams {
                    nh: nh as u32,
                    nkv: nkv as u32,
                    len: len as u32,
                    lo: lo as u32,
                    scale: 1.0 / (hd as f32).sqrt(),
                    has_gate: 0,
                    g_stride: 0,
                    g_off: 0,
                    nsplit: n.div_ceil(chunk) as u32,
                    chunk: chunk as u32,
                    _p: [0; 2],
                };
                for which in 0..2 {
                    let (name, g, (b, kb, vb)) = if which == 0 {
                        (format!("dec_attn_{d}_{gf}"), gf, (&wf, 0, half * hd * 4))
                    } else {
                        (format!("dec_attn_q_{d}_{gq}"), gq, (&wb, 0, half * rb))
                    };
                    let pipe = be.named_pipeline(&name).unwrap();
                    timed_conc(&be, |e| {
                        e.pipe(pipe);
                        e.buf(wq.id, wq.offset_bytes, 0);
                        e.buf(b.id, b.offset_bytes + kb, 1);
                        e.buf(b.id, b.offset_bytes + vb, 2);
                        e.buf(wo[which].id, wo[which].offset_bytes, 3);
                        e.buf(wq.id, wq.offset_bytes, 4);
                        e.bytes(&p, 5);
                        e.buf(wp.id, wp.offset_bytes, 6);
                        e.dispatch((nh / g, p.nsplit as usize), 256);
                        if p.nsplit > 1 {
                            e.barrier();
                            e.pipe(combine);
                            e.buf(wp.id, wp.offset_bytes, 0);
                            e.buf(wo[which].id, wo[which].offset_bytes, 1);
                            e.buf(wq.id, wq.offset_bytes, 2);
                            e.bytes(&p, 3);
                            e.bytes(&(hd as u32), 4);
                            e.dispatch((nh, 1), e.fit(256, 32));
                        }
                    });
                }
                let line = format!("{nh}x{hd} kv {nkv} len {len} lo {lo} (grp {gq} / {gf})");
                assert!(
                    outs[0].iter().all(|x| x.is_finite()) && outs[0].iter().any(|&x| x != 0.0),
                    "{line}: degenerate"
                );
                let diff = outs[0]
                    .iter()
                    .zip(outs[1].iter())
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert!(diff == 0, "{line}: {diff} of {} outputs differ", nh * hd);
            }
        }
        // A prompt chunk: `pff_q_*` / `pffs_q_*` against `pff_*` / `pffs_*` over the widened rows.
        for (nh, nkv, hd) in [(32usize, 8usize, 128usize), (16, 2, 64), (8, 4, 256), (4, 1, 512)] {
            let rb = crate::kv_q8::row_bytes(hd);
            let (kern, qt, threads) = match hd {
                256 => ("pffs_%256".to_string(), 32, 256),
                512 => ("pffs_%512".to_string(), 16, 256),
                _ => (format!("pff_%{hd}"), 32, 128),
            };
            for (start, t, window) in [(0usize, 5usize, 0usize), (0, 100, 0), (300, 77, 0), (300, 128, 64)] {
                // (A device without the f32 kernel has no q8 one either.)
                if be.named_pipeline(&kern.replace('%', "")).is_none() {
                    assert!(be.named_pipeline(&kern.replace('%', "q_")).is_none());
                    continue;
                }
                // (Rows of room past the chunk: the f32 kernels read a short chunk's last block
                // as 8 keys, as a plan's copy has the room.)
                let len = start + t + 8;
                let raw = rnd(2 * len * nkv * hd, 3.0, &mut seed);
                let mut qb = PageVec::<u8>::zeroed(2 * len * nkv * rb);
                crate::kv_q8::quant_rows(&mut qb, &raw, hd);
                let wide = crate::kv_q8::dequant_rows(&qb, hd);
                let mut fb = PageVec::<f32>::zeroed(wide.len());
                fb.copy_from_slice(&wide);
                let half = len * nkv;
                let q = rnd(t * nh * hd, 2.0, &mut seed);
                let outs: Vec<PageVec<f32>> = (0..2).map(|_| PageVec::<f32>::zeroed(t * nh * hd)).collect();
                let (wq, wf, wb) = (w32(&q), w32(&fb), w8(&qb));
                let wo: Vec<_> = outs.iter().map(&w32).collect();
                let a: [u32; 12] = [
                    start as u32,
                    t as u32,
                    nh as u32,
                    nkv as u32,
                    (1.0 / (hd as f32).sqrt()).to_bits(),
                    window as u32,
                    (nh * hd) as u32,
                    (nh * hd) as u32,
                    0,
                    0,
                    0,
                    0,
                ];
                for which in 0..2 {
                    let (name, (b, vb)) = if which == 0 {
                        (kern.replace('%', ""), (&wf, half * hd * 4))
                    } else {
                        (kern.replace('%', "q_"), (&wb, half * rb))
                    };
                    let pipe = be.named_pipeline(&name).unwrap_or_else(|| panic!("{name} missing"));
                    timed_conc(&be, |e| {
                        e.pipe(pipe);
                        e.buf(wq.id, wq.offset_bytes, 0);
                        e.buf(b.id, b.offset_bytes, 1);
                        e.buf(b.id, b.offset_bytes + vb, 2);
                        e.buf(wo[which].id, wo[which].offset_bytes, 3);
                        e.buf(wq.id, wq.offset_bytes, 4);
                        e.bytes(&a, 5);
                        e.dispatch((t.div_ceil(qt), nh), threads);
                    });
                }
                let line = format!("{kern} {nh}x{hd} kv {nkv}: {t} queries from {start}, window {window}");
                assert!(
                    outs[0].iter().all(|x| x.is_finite()) && outs[0].iter().any(|&x| x != 0.0),
                    "{line}: degenerate"
                );
                assert!(bits(&outs[0]) == bits(&outs[1]), "{line}: other bits over q8 rows");
            }
        }
    }

    /// Decode attention kernels (`MOp::Attn`'s, split over key chunks as a step splits them, and
    /// the combine): GPU time of one token's attention over `n` cached positions and the cache
    /// bytes read per second, outputs checked against the first kernel. `OXINFER_AB_SHAPES=nh:nkv:hd,..`,
    /// `OXINFER_AB_N=8192,32768`, `OXINFER_AB_PIPES=dec_attn_%d_%g:4,dec_attn_h_%d_%g:2` (kernel and
    /// bytes per cached value, 1 for q8 rows, e.g. `dec_attn_q_%d_%g:1:4`; `%d` / `%g` are the
    /// kernel's D and G).
    #[test]
    #[ignore]
    fn dec_attn_bench() {
        let be = MetalBackend::new().unwrap();
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
        let mut seed = 5u64;
        let combine = be.named_pipeline("dec_attn_combine").unwrap();
        for shape in env("OXINFER_AB_SHAPES", "32:8:64,32:8:128,16:4:256,16:2:512").split(',') {
            let v: Vec<usize> = shape.split(':').map(|x| x.parse().unwrap()).collect();
            let (nh, nkv, hd) = (v[0], v[1], v[2]);
            let d = hd / 32;
            let grp = [8, 4, 2, 1]
                .into_iter()
                .find(|&g| (nh / nkv).is_multiple_of(g) && g * d <= 16)
                .unwrap_or(1);
            for n in env("OXINFER_AB_N", "8192,32768").split(',').map(|x| x.parse::<usize>().unwrap()) {
                let rnd = |len: usize, amp: f32, seed: &mut u64| {
                    let mut v = PageVec::<f32>::zeroed(len);
                    v.iter_mut().for_each(|x| *x = lcg(seed) * amp);
                    v
                };
                let q = rnd(nh * hd, 4.0, &mut seed);
                let kc = rnd(n * nkv * hd, 4.0, &mut seed);
                let vc = rnd(n * nkv * hd, 2.0, &mut seed);
                let h16 = |c: &PageVec<f32>| {
                    let mut h = PageVec::<u16>::zeroed(c.len());
                    h.iter_mut().zip(c.iter()).for_each(|(h, &x)| *h = half::f16::from_f32(x).to_bits());
                    h
                };
                // OXINFER_AB_LAYERS=L: half caches of L layers attended one after the other (as a
                // pass does: none of them stays in the caches), timed per layer.
                let layers: usize = env("OXINFER_AB_LAYERS", "1").parse().unwrap();
                let half: Vec<(PageVec<u16>, PageVec<u16>)> = (0..layers).map(|_| (h16(&kc), h16(&vc))).collect();
                let rb = crate::kv_q8::row_bytes(hd);
                let q8 = |c: &PageVec<f32>| {
                    let mut b = PageVec::<u8>::zeroed(c.len() / hd * rb);
                    crate::kv_q8::quant_rows(&mut b, c, hd);
                    b
                };
                let qrows: Vec<(PageVec<u8>, PageVec<u8>)> = (0..layers).map(|_| (q8(&kc), q8(&vc))).collect();
                let w8 = |v: &PageVec<u8>| be.wrap(v.as_ptr(), v.len()).unwrap();
                let wqr: Vec<_> = qrows.iter().map(|(k, v)| (w8(k), w8(v))).collect();
                let w32 = |v: &PageVec<f32>| be.wrap(v.as_ptr() as *const u8, v.len() * 4).unwrap();
                let w16 = |v: &PageVec<u16>| be.wrap(v.as_ptr() as *const u8, v.len() * 2).unwrap();
                let (wq, wk, wv) = (w32(&q), w32(&kc), w32(&vc));
                let wh: Vec<_> = half.iter().map(|(k, v)| (w16(k), w16(v))).collect();
                let max_split: usize = env("OXINFER_AB_SPLIT", &ATTN_MAX_SPLIT.to_string()).parse().unwrap();
                let part = PageVec::<f32>::zeroed(nh * max_split * (hd + 2));
                let wp = w32(&part);
                let outs: Vec<PageVec<f32>> = (0..4).map(|_| PageVec::<f32>::zeroed(nh * hd)).collect();
                let wo: Vec<_> = outs.iter().map(&w32).collect();
                let chunk = n.div_ceil(max_split).next_multiple_of(256).max(256);
                let p = AttnParams {
                    nh: nh as u32,
                    nkv: nkv as u32,
                    len: n as u32,
                    lo: 0,
                    scale: 1.0 / (hd as f32).sqrt(),
                    has_gate: 0,
                    g_stride: 0,
                    g_off: 0,
                    nsplit: n.div_ceil(chunk) as u32,
                    chunk: chunk as u32,
                    _p: [0; 2],
                };
                let mut line = format!("{nh}x{hd} kv {nkv} n={n} grp {grp}");
                for (pi, spec) in env("OXINFER_AB_PIPES", "dec_attn_%d_%g:4,dec_attn_h_%d_%g:2")
                    .split(',')
                    .enumerate()
                    .take(4)
                {
                    let mut it = spec.split(':');
                    let name = it.next().unwrap();
                    let bpv: usize = it.next().unwrap().parse().unwrap();
                    // (An optional third field: query heads per threadgroup other than the plan's.)
                    let grp: usize = it.next().map_or(grp, |g| g.parse().unwrap());
                    let name = name.replace("%d", &d.to_string()).replace("%g", &grp.to_string());
                    let Some(pipe) = be.named_pipeline(&name) else {
                        let _ = write!(line, " {name}: missing");
                        continue;
                    };
                    let nl = if bpv <= 2 { layers } else { 1 };
                    let enc1 = |e: &FastEnc, li: usize| {
                        let (k, v) = match bpv {
                            2 => (&wh[li].0, &wh[li].1),
                            1 => (&wqr[li].0, &wqr[li].1),
                            _ => (&wk, &wv),
                        };
                        e.pipe(pipe);
                        e.buf(wq.id, wq.offset_bytes, 0);
                        e.buf(k.id, k.offset_bytes, 1);
                        e.buf(v.id, v.offset_bytes, 2);
                        e.buf(wo[pi].id, wo[pi].offset_bytes, 3);
                        e.buf(wq.id, wq.offset_bytes, 4);
                        e.bytes(&p, 5);
                        e.buf(wp.id, wp.offset_bytes, 6);
                        e.dispatch((nh / grp, p.nsplit as usize), 256);
                        e.barrier();
                        e.pipe(combine);
                        e.buf(wp.id, wp.offset_bytes, 0);
                        e.buf(wo[pi].id, wo[pi].offset_bytes, 1);
                        e.buf(wq.id, wq.offset_bytes, 2);
                        e.bytes(&p, 3);
                        e.bytes(&(hd as u32), 4);
                        e.dispatch((nh, 1), e.fit(256, 32));
                        e.barrier();
                    };
                    let enc = |e: &FastEnc| (0..nl).for_each(|li| enc1(e, li));
                    timed(&be, |e| enc(e));
                    let mut best = f64::MAX;
                    for _ in 0..8 {
                        best = best.min(timed(&be, |e| (0..4).for_each(|_| enc(e))) / (4 * nl) as f64);
                    }
                    let mut err = String::new();
                    if pi > 0 {
                        let (mut dd, mut m) = (0f32, 0f32);
                        for (x, y) in outs[0].iter().zip(outs[pi].iter()) {
                            dd = dd.max((x - y).abs());
                            m = m.max(x.abs());
                        }
                        err = format!(" (d {:.1e})", dd / m);
                    }
                    let bytes = (2 * n * nkv * if bpv == 1 { rb } else { hd * bpv }) as f64;
                    let _ = write!(line, " | {name}: {:.1} us {:.0} GB/s{err}", best * 1e6, bytes / best / 1e9);
                }
                println!("{line}");
            }
        }
    }

    /// Prefill attention kernels (`PfFlash`'s): GPU time of a chunk's causal attention over an f32
    /// cache (and its half copy, buffers 6 and 7), outputs checked against the first pipeline. `OXINFER_AB_SHAPES=nh:nkv:hd,..`,
    /// `OXINFER_AB_T=512,2048` (queries), `OXINFER_AB_START=0` (cached positions before them),
    /// `OXINFER_AB_WINDOW=0`, `OXINFER_AB_PIPES=pff_128:32:128,pfm_128:32:128` (kernel, queries
    /// and threads per threadgroup; `%` in a name is replaced by the head size).
    #[test]
    #[ignore]
    fn pf_attn_bench() {
        let be = MetalBackend::new().unwrap();
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
        let start: usize = env("OXINFER_AB_START", "0").parse().unwrap();
        // OXINFER_AB_SCALE: the attention scale (default 1 / sqrt(hd)); OXINFER_AB_AMP: the
        // queries' and keys' amplitude (uniform in +-AMP / 2, default 6).
        let amp: f32 = env("OXINFER_AB_AMP", "6").parse().unwrap();
        let window: usize = env("OXINFER_AB_WINDOW", "0").parse().unwrap();
        let mut seed = 11u64;
        for shape in env("OXINFER_AB_SHAPES", "32:8:128").split(',') {
            let v: Vec<usize> = shape.split(':').map(|x| x.parse().unwrap()).collect();
            let (nh, nkv, hd) = (v[0], v[1], v[2]);
            for t in env("OXINFER_AB_T", "512,2048").split(',').map(|x| x.parse::<usize>().unwrap()) {
                let n = start + t;
                let q: PageVec<f32> = {
                    let mut q = PageVec::<f32>::zeroed(t.next_multiple_of(128) * nh * hd);
                    q.iter_mut().for_each(|x| *x = lcg(&mut seed) * amp);
                    q
                };
                let mut kc = PageVec::<f32>::zeroed(n.next_multiple_of(128) * nkv * hd);
                let mut vc = PageVec::<f32>::zeroed(n.next_multiple_of(128) * nkv * hd);
                kc.iter_mut().for_each(|x| *x = lcg(&mut seed) * amp);
                vc.iter_mut().for_each(|x| *x = lcg(&mut seed) * 2.0);
                // Half copies of the cache (`pfm_*` reads those).
                let half_of = |c: &PageVec<f32>| {
                    let mut h = PageVec::<u16>::zeroed(c.len());
                    h.iter_mut().zip(c.iter()).for_each(|(h, &x)| *h = half::f16::from_f32(x).to_bits());
                    h
                };
                let (kh, vh) = (half_of(&kc), half_of(&vc));
                let wkh = be.wrap(kh.as_ptr() as *const u8, kh.len() * 2).unwrap();
                let wvh = be.wrap(vh.as_ptr() as *const u8, vh.len() * 2).unwrap();
                let outs: Vec<PageVec<f32>> = (0..2).map(|_| PageVec::<f32>::zeroed(t.next_multiple_of(128) * nh * hd)).collect();
                let wq = be.wrap(q.as_ptr() as *const u8, q.len() * 4).unwrap();
                let wk = be.wrap(kc.as_ptr() as *const u8, kc.len() * 4).unwrap();
                let wv = be.wrap(vc.as_ptr() as *const u8, vc.len() * 4).unwrap();
                let wo: Vec<_> = outs
                    .iter()
                    .map(|o| be.wrap(o.as_ptr() as *const u8, o.len() * 4).unwrap())
                    .collect();
                let a: [u32; 12] = [
                    start as u32,
                    t as u32,
                    nh as u32,
                    nkv as u32,
                    std::env::var("OXINFER_AB_SCALE")
                        .ok()
                        .and_then(|v| v.parse::<f32>().ok())
                        .unwrap_or(1.0 / (hd as f32).sqrt())
                        .to_bits(),
                    window as u32,
                    (nh * hd) as u32,
                    (nh * hd) as u32,
                    0,
                    0,
                    0,
                    0,
                ];
                let pipes = env("OXINFER_AB_PIPES", "pff_%:32:128,pfm_%:32:128");
                let mut line = format!("{nh}x{hd} kv {nkv} t={t} start={start}");
                let flops = {
                    // Causal pairs (within the window) times 4 hd flops per head.
                    let pairs: usize = (start..n).map(|p| if window > 0 { (p + 1).min(window) } else { p + 1 }).sum();
                    4.0 * (pairs * hd * nh) as f64
                };
                for (pi, spec) in pipes.split(',').enumerate() {
                    let mut it = spec.split(':');
                    let name = it.next().unwrap().replace('%', &hd.to_string());
                    let qt: usize = it.next().unwrap().parse().unwrap();
                    let threads: usize = it.next().unwrap().parse().unwrap();
                    let Some(pipe) = be.named_pipeline(&name) else {
                        let _ = write!(line, " {name}: missing");
                        continue;
                    };
                    let o = (pi > 0) as usize;
                    let enc = |e: &FastEnc| {
                        e.pipe(pipe);
                        e.buf(wq.id, wq.offset_bytes, 0);
                        e.buf(wk.id, wk.offset_bytes, 1);
                        e.buf(wv.id, wv.offset_bytes, 2);
                        e.buf(wo[o].id, wo[o].offset_bytes, 3);
                        e.buf(wq.id, wq.offset_bytes, 4);
                        e.bytes(&a, 5);
                        e.buf(wkh.id, wkh.offset_bytes, 6);
                        e.buf(wvh.id, wvh.offset_bytes, 7);
                        e.dispatch((t.div_ceil(qt), nh), threads);
                    };
                    timed(&be, |e| enc(e));
                    let mut best = f64::MAX;
                    for _ in 0..8 {
                        best = best.min(timed(&be, |e| (0..4).for_each(|_| enc(e))) / 4.0);
                    }
                    let mut err = String::new();
                    if pi > 0 {
                        let (mut d, mut m) = (0f32, 0f32);
                        for (x, y) in outs[0][..t * nh * hd].iter().zip(&outs[1][..t * nh * hd]) {
                            d = d.max((x - y).abs());
                            m = m.max(x.abs());
                        }
                        err = format!(" (d {:.1e})", d / m);
                    }
                    let _ = write!(line, " {name}: {:.3} ms {:.1} TF{err}", best * 1e3, flops / best / 1e12);
                }
                println!("{line}");
            }
        }
    }

    /// A fused gate/up GEMM must produce the same activation as the
    /// two projections followed by silu_half, including its row scales.
    #[test]
    fn grouped_simd_pairs_match_separate_projections() {
        let be = MetalBackend::new().unwrap();
        let Some(m) = be.mma.as_ref().filter(|m| !m.units) else { return };
        let f = Fns::new(&be);
        const N: usize = 256;
        const D: usize = 128;
        const ROWS: usize = 208;
        // All tile classes, including a partial 16 and a partial 32.
        let tiles = [
            ("_l", 0, 128, 0),
            ("", 0, 160, 128),
            ("", 160, 24, 0),
            ("_s", 184, 16, 0),
            ("_s", 200, 8, 0),
        ];
        let mut seed = 29u64;
        let mut x = PageVec::<u16>::zeroed(ROWS * N);
        for v in x.iter_mut() {
            *v = half::f16::from_f32(lcg(&mut seed) * 1024.0).to_bits();
        }
        let scales: [f32; ROWS] = std::array::from_fn(|i| (i % 5 + 1) as f32 / 8192.0);
        let xb = be.wrap(x.as_ptr().cast(), x.len() * 2).unwrap();
        let tmp = PageVec::<f32>::zeroed(2 * ROWS * D);
        let scratch = be.wrap(tmp.as_ptr().cast(), tmp.len() * 4).unwrap();
        let n = ROWS * D / 2;
        let mut out = PageVec::<u32>::zeroed((n + ROWS).next_multiple_of(1024));
        let yb = be.wrap(out.as_ptr().cast(), out.len() * 4).unwrap();
        use GgmlType::*;
        for kind in [Q4_K, Q5_K, IQ4_XS, IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S] {
            let data = crate::ggml::random_blocks(kind, 2 * N * D / kind.block_size(), &mut seed);
            let mut weights = PageVec::<u8>::zeroed(data.len().next_multiple_of(4096));
            weights[..data.len()].copy_from_slice(&data);
            let wb = be.wrap(weights.as_ptr(), weights.len()).unwrap();
            let base = be.buffer_gpu_address(wb.id) + wb.offset_bytes as u64;
            let up = base + (data.len() / 2) as u64;
            let rb = kind.row_bytes(N) as u32;
            for gelu in [0u32, 1] {
                let mut run = |paired: bool| {
                    out.fill(u32::MAX);
                    let (ok, _) = run_concurrent(&be, &f, &[std::ops::Range { start: 0, end: 1 }], |e, _| {
                        e.use_resources(&[wb.id]);
                        let proj = |ep: u64, offset| {
                            let name = if paired { "mmagq" } else { "mmag" };
                            let width = if paired { 2 * D } else { D };
                            for (suffix, start, count, first) in tiles {
                                e.pipe(be.named_pipeline(&format!("{name}_{}{suffix}", kind.name())).unwrap());
                                e.bytes(&[ep, ep], 0);
                                e.bytes(&[0u32, start, count, first], 1);
                                e.buf(xb.id, xb.offset_bytes, 2);
                                e.buf(scratch.id, scratch.offset_bytes + offset, 3);
                                e.bytes(
                                    &crate::metal::MmaParams {
                                        n_out: width as u32,
                                        n_in: N as u32,
                                        w_off: 0,
                                        s_off: rb,
                                        rows: ROWS as u32,
                                        _p: [D as u32, rb, gelu],
                                    },
                                    4,
                                );
                                e.bytes(&scales, 5);
                                if paired {
                                    e.bytes(&[up, up], 6);
                                }
                                e.dispatch((width / 64, 1), 128);
                            }
                        };
                        proj(base, 0);
                        if !paired {
                            proj(up, ROWS * D * 4);
                        }
                        e.barrier();
                        e.pipe(if paired { m.x_half } else { m.silu_half });
                        e.buf(scratch.id, scratch.offset_bytes, 0);
                        e.buf(yb.id, yb.offset_bytes, 1);
                        e.buf(yb.id, yb.offset_bytes + n * 4, 2);
                        if paired {
                            e.bytes(&[D as u32, 0, D as u32, 0], 3);
                            e.buf(xb.id, xb.offset_bytes, 4);
                        } else {
                            e.bytes(&[D as u32, gelu, ROWS as u32, 0], 3);
                        }
                        e.dispatch((ROWS, 1), 256);
                    });
                    assert!(ok);
                    out[..n + ROWS].to_vec()
                };
                let (want, got) = (run(false), run(true));
                assert!(want[n..].iter().all(|&v| f32::from_bits(v).is_finite()));
                for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                    assert_eq!(a, b, "{kind:?} gelu={gelu} activation word {i}");
                }
            }
        }
    }

    /// The prefill plans' grouped expert GEMMs (`mmag_<fmt>` with `_l` / `_s`, one grid per tile
    /// size, tiles as `pf_route` cuts them) at Qwen4-35B-A3B's shapes: `OXINFER_GG_KINDS=Q4_K,..`,
    /// `OXINFER_GG_SHAPE=n_out x n_in` (512x2048: the gate / up GEMMs; 2048x512: the down ones),
    /// `OXINFER_GG_T` tokens (512) of `OXINFER_GG_K` experts (8) of `OXINFER_GG_NE` (256), routed
    /// uniformly at random; `OXINFER_GG_PIPES=mmag,..` kernel prefixes (`name:rows:threads` for
    /// the 32- and 16-row grids of other geometries; 64 rows of 128 threads by default), each
    /// timed (best GPU time of a grid set over several rounds) and its outputs compared with the
    /// first's bit for bit.
    #[test]
    #[ignore]
    fn pf_grouped_bench() {
        let be = MetalBackend::new().unwrap();
        if be.mma.is_none() {
            return;
        }
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
        let (n_out, n_in) = {
            let s = env("OXINFER_GG_SHAPE", "512x2048");
            let (a, b) = s.split_once('x').unwrap();
            (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())
        };
        let t: usize = env("OXINFER_GG_T", "512").parse().unwrap();
        let k: usize = env("OXINFER_GG_K", "8").parse().unwrap();
        let ne: usize = env("OXINFER_GG_NE", "256").parse().unwrap();
        let pipes: Vec<String> = env("OXINFER_GG_PIPES", "mmag").split(',').map(String::from).collect();
        let gpad = if crate::metal::gpu_class() == crate::metal::GpuClass::M3 {
            8
        } else {
            16
        };
        let gtm = 32usize;
        let mut seed = 9u64;
        // Rows per expert: k distinct experts per token.
        let mut cnt = vec![0usize; ne];
        for _ in 0..t {
            let mut v: Vec<usize> = Vec::new();
            while v.len() < k {
                let e = ((lcg(&mut seed) + 0.5) * ne as f32) as usize % ne;
                if !v.contains(&e) {
                    v.push(e);
                }
            }
            v.iter().for_each(|&e| cnt[e] += 1);
        }
        // `pf_route`'s tiles: [expert, segment start, segment length, tile start] by class.
        let mut cls: [Vec<[u32; 4]>; 3] = Default::default();
        let mut rows = 0usize;
        for (e, &c) in cnt.iter().enumerate() {
            let l = c.next_multiple_of(gpad);
            let tile = |t0: usize| [e as u32, rows as u32, l as u32, t0 as u32];
            let mut t0 = 0;
            while t0 + 128 <= l {
                cls[0].push(tile(t0));
                t0 += 128;
            }
            while t0 < l && (t0 + gtm <= l || l - t0 > 16) {
                cls[1].push(tile(t0));
                t0 += gtm;
            }
            if t0 < l {
                cls[2].push(tile(t0));
            }
            rows += l;
        }
        let ntile = [cls[0].len(), cls[1].len(), cls[2].len()];
        let tiles: Vec<u32> = cls.concat().into_iter().flatten().collect();
        let mut tv = PageVec::<u32>::zeroed(tiles.len().next_multiple_of(1024));
        tv[..tiles.len()].copy_from_slice(&tiles);
        let tb = be.wrap(tv.as_ptr() as *const u8, tv.len() * 4).unwrap();
        let mut xh = PageVec::<u16>::zeroed((rows * n_in).next_multiple_of(2048));
        for v in xh.iter_mut() {
            *v = half::f16::from_f32(lcg(&mut seed) * 8192.0).to_bits();
        }
        let mut rs = PageVec::<f32>::zeroed(rows.next_multiple_of(1024));
        rs.iter_mut().for_each(|v| *v = 1.0 / 8192.0);
        let xb = be.wrap(xh.as_ptr() as *const u8, xh.len() * 2).unwrap();
        let rb = be.wrap(rs.as_ptr() as *const u8, rs.len() * 4).unwrap();
        let ys: Vec<PageVec<f32>> = (0..2)
            .map(|_| PageVec::<f32>::zeroed((rows * n_out).next_multiple_of(1024)))
            .collect();
        let yb: Vec<_> = ys.iter().map(|y| be.wrap(y.as_ptr() as *const u8, y.len() * 4).unwrap()).collect();
        println!("t={t} k={k} experts={ne} rows={rows} tiles 128/32/16: {ntile:?}");
        for kind in env("OXINFER_GG_KINDS", "Q4_K").split(',') {
            let kt = GGUF_GPU_TYPES.iter().copied().find(|x| x.name() == kind).unwrap();
            let rbytes = kt.row_bytes(n_in);
            let esz = (rbytes * n_out).next_multiple_of(4096);
            let mut w = PageVec::<u8>::zeroed(ne * esz);
            for e in 0..ne {
                let v = crate::ggml::random_blocks(kt, n_out * n_in / kt.block_size(), &mut seed);
                w[e * esz..e * esz + v.len()].copy_from_slice(&v);
            }
            let wb = be.wrap(w.as_ptr(), w.len()).unwrap();
            let base = be.buffer_gpu_address(wb.id) + wb.offset_bytes as u64;
            let mut ep = PageVec::<u64>::zeroed((2 * ne).next_multiple_of(512));
            for e in 0..ne {
                ep[2 * e] = base + (e * esz) as u64;
                ep[2 * e + 1] = base + (e * esz) as u64;
            }
            let eb = be.wrap(ep.as_ptr() as *const u8, ep.len() * 8).unwrap();
            let mut best = vec![f64::MAX; pipes.len()];
            let mut same = vec![String::new(); pipes.len()];
            for _round in 0..5 {
                for (pi, spec) in pipes.iter().enumerate() {
                    // name:rows:threads (rows a threadgroup, 64 / 128 by default).
                    let mut it = spec.split(':');
                    let pre = it.next().unwrap();
                    let tr: usize = it.next().map_or(64, |v| v.parse().unwrap());
                    let tth: usize = it.next().map_or(128, |v| v.parse().unwrap());
                    let names = [format!("{pre}_{kind}_l"), format!("{pre}_{kind}"), format!("{pre}_{kind}_s")];
                    let Some(ps) = names.iter().map(|n| be.named_pipeline(n)).collect::<Option<Vec<Id>>>() else {
                        println!("{pre}: no kernels for {kind}");
                        continue;
                    };
                    let enc = |e: &FastEnc, y: usize| {
                        e.use_resources(&[wb.id]);
                        let mut first = 0;
                        for (c, &pipe) in ps.iter().enumerate() {
                            if ntile[c] > 0 {
                                e.pipe(pipe);
                                e.buf(eb.id, eb.offset_bytes, 0);
                                e.buf(tb.id, tb.offset_bytes + first * 16, 1);
                                e.buf(xb.id, xb.offset_bytes, 2);
                                e.buf(yb[y].id, yb[y].offset_bytes, 3);
                                e.bytes(
                                    &crate::metal::MmaParams {
                                        n_out: n_out as u32,
                                        n_in: n_in as u32,
                                        w_off: 0,
                                        s_off: rbytes as u32,
                                        rows: rows as u32,
                                        _p: [0; 3],
                                    },
                                    4,
                                );
                                e.buf(rb.id, rb.offset_bytes, 5);
                                if c == 0 {
                                    e.dispatch((n_out / 64, ntile[c]), 128);
                                } else {
                                    e.dispatch((n_out / tr, ntile[c]), tth);
                                }
                            }
                            first += ntile[c];
                        }
                    };
                    let t0 = std::time::Instant::now();
                    while t0.elapsed().as_millis() < 100 {
                        timed(&be, |e| enc(e, 1));
                    }
                    let reps = 8;
                    let g = (0..3)
                        .map(|_| timed(&be, |e| (0..reps).for_each(|_| enc(e, 1))) / reps as f64)
                        .fold(f64::MAX, f64::min);
                    best[pi] = best[pi].min(g);
                    if pi == 0 {
                        timed(&be, |e| enc(e, 0));
                    } else if same[pi].is_empty() {
                        let (a, b) = (&ys[0][..rows * n_out], &ys[1][..rows * n_out]);
                        let diff = a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                        let err = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                        same[pi] = format!("{diff} of {} differ (max {err:.2e})", a.len());
                    }
                }
            }
            let flops = 2.0 * (t * k * n_out * n_in) as f64;
            for (pi, pre) in pipes.iter().enumerate() {
                println!(
                    "{kind:>6} {n_out}x{n_in} {pre:>10}: {:7.1} us {:5.1} TFLOP/s {:4.0} GB/s {}",
                    best[pi] * 1e6,
                    flops / best[pi] / 1e12,
                    (ne * rbytes * n_out) as f64 / best[pi] / 1e9,
                    same[pi]
                );
            }
        }
    }

    /// Matrix-unit GEMM kernel throughput (GPU time, several matrices per command buffer so the
    /// weights come from memory): `OXINFER_GB_SHAPES=n_outxn_in,..`, `OXINFER_GB_T=512,2048`,
    /// `OXINFER_GB_KINDS=Q8_0,Q4_K`, `OXINFER_GB_PIPES=mma:128,mma2:128` (kernel prefix and token
    /// tile; outputs checked against the first).
    #[test]
    #[ignore]
    fn mma_gemm_bench() {
        let be = MetalBackend::new().unwrap();
        if be.mma.is_none() {
            return;
        }
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
        let shapes: Vec<(usize, usize)> = env("OXINFER_GB_SHAPES", "3840x3840,15360x3840,3840x15360")
            .split(',')
            .map(|s| {
                let (a, b) = s.split_once('x').unwrap();
                (a.parse().unwrap(), b.parse().unwrap())
            })
            .collect();
        let ts: Vec<usize> = env("OXINFER_GB_T", "512,2048").split(',').map(|v| v.parse().unwrap()).collect();
        // name:tm:tn:s(wap):threads:f(ile):splits (K split in parts, part sums apart); a name
        // with % is the kernel name with the type there, else name_TYPE.
        type Pipe = (String, usize, usize, bool, usize, bool, usize);
        let pipes: Vec<Pipe> = env("OXINFER_GB_PIPES", "mma:128")
            .split(',')
            .map(|v| {
                let mut it = v.split(':');
                let n = it.next().unwrap().to_string();
                let tm = it.next().map_or(128, |x| x.parse().unwrap());
                let tn = it.next().map_or(64, |x| x.parse().unwrap());
                let swap = it.next() == Some("s");
                let threads = it.next().filter(|x| !x.is_empty()).map_or(128, |x| x.parse().unwrap());
                let file = it.next() == Some("f");
                (n, tm, tn, swap, threads, file, it.next().map_or(1, |x| x.parse().unwrap()))
            })
            .collect();
        let mut seed = 7u64;
        for kind in env("OXINFER_GB_KINDS", "Q8_0").split(',') {
            let k = GGUF_GPU_TYPES.iter().copied().find(|t| t.name() == kind).unwrap();
            for &(n_out, n_in) in &shapes {
                let data = crate::ggml::random_blocks(k, n_out * n_in / k.block_size(), &mut seed);
                let copies = (512usize << 20).div_ceil(data.len()).clamp(2, 16);
                let dlen = data.len().next_multiple_of(4096);
                let mut big = PageVec::<u8>::zeroed(copies * dlen);
                for c in 0..copies {
                    big[c * dlen..c * dlen + data.len()].copy_from_slice(&data);
                }
                // OXINFER_GB_FILE=path: the weights read from a mapped file instead (any bytes).
                let file = std::env::var("OXINFER_GB_FILE")
                    .ok()
                    .map(|f| unsafe { memmap2::Mmap::map(&std::fs::File::open(f).unwrap()).unwrap() });
                let wa = be.wrap(big.as_ptr(), big.len()).unwrap();
                let anon: Vec<(Id, usize)> = (0..copies).map(|c| (wa.id, wa.offset_bytes + c * dlen)).collect();
                // The GGUF's tensors of this shape and type (real weights), as many copies.
                let real: Vec<(Id, usize)> = match (&file, std::env::var("OXINFER_GB_FILE")) {
                    (Some(m), Ok(f)) => crate::gguf::read_header(std::path::Path::new(&f))
                        .unwrap()
                        .tensors
                        .iter()
                        .filter(|t| t.ne.len() == 2 && t.ne[0] == n_in && t.ne[1] == n_out && GgmlType::from_id(t.ggml_type) == Some(k))
                        .map(|t| {
                            let b = be.wrap(unsafe { m.as_ptr().add(t.start) }, t.end - t.start).unwrap();
                            (b.id, b.offset_bytes)
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                let tmax = *ts.iter().max().unwrap();
                let rows_max = tmax.next_multiple_of(128);
                let mut xh = PageVec::<u16>::zeroed((rows_max * n_in).next_multiple_of(2048));
                // OXINFER_GB_X=zero|gauss: other activations (gauss: normal with a few outliers
                // at the row maximum, as real hidden states).
                let xm = std::env::var("OXINFER_GB_X").unwrap_or_default();
                for (i, v) in xh.iter_mut().enumerate() {
                    let r = lcg(&mut seed);
                    let f = match xm.as_str() {
                        "zero" => 0.0,
                        "gauss" if i % n_in == 7 => 16000.0,
                        "gauss" => {
                            let r2 = lcg(&mut seed);
                            (-2.0 * (r + 0.5 + 1e-7).ln()).sqrt() * (std::f32::consts::TAU * r2).cos() * 300.0
                        }
                        _ => r * 8192.0,
                    };
                    *v = half::f16::from_f32(f).to_bits();
                }
                let mut rs = PageVec::<f32>::zeroed(rows_max.next_multiple_of(1024));
                rs.iter_mut().for_each(|v| *v = 1.0 / 8192.0);
                let ys: Vec<PageVec<f32>> = (0..2)
                    .map(|_| PageVec::<f32>::zeroed((4 * rows_max * n_out).next_multiple_of(1024)))
                    .collect();
                let xb = be.wrap(xh.as_ptr() as *const u8, xh.len() * 2).unwrap();
                let rb = be.wrap(rs.as_ptr() as *const u8, rs.len() * 4).unwrap();
                let yb: Vec<_> = ys.iter().map(|y| be.wrap(y.as_ptr() as *const u8, y.len() * 4).unwrap()).collect();
                let rbytes = k.row_bytes(n_in);
                for &t in &ts {
                    let mut line = format!("{kind:>5} {n_out:>6}x{n_in:<6} t={t:<5}");
                    let mut best = vec![f64::MAX; pipes.len()];
                    let mut errs = vec![String::new(); pipes.len()];
                    let mut warm = true;
                    for _round in 0..6 {
                        for (pi, (name, tm, tn, swap, threads, from_file, splits)) in pipes.iter().enumerate() {
                            let src = if *from_file { &real } else { &anon };
                            if src.is_empty() {
                                continue;
                            }
                            let rows = t.next_multiple_of(*tm);
                            let pname = if name.contains('%') {
                                name.replace('%', kind)
                            } else {
                                format!("{name}_{kind}")
                            };
                            let Some(pipe) = be.named_pipeline(&pname) else {
                                continue;
                            };
                            let enc = |e: &FastEnc, c: usize, y: usize| {
                                e.pipe(pipe);
                                let (wid, woff) = src[c % src.len()];
                                e.buf(wid, woff, 0);
                                e.buf(wid, woff, 1);
                                e.buf(xb.id, xb.offset_bytes, 2);
                                e.buf(yb[y].id, yb[y].offset_bytes, 3);
                                e.bytes(
                                    &crate::metal::MmaParams {
                                        n_out: n_out as u32,
                                        n_in: n_in as u32,
                                        w_off: 0,
                                        s_off: rbytes as u32,
                                        rows: rows as u32,
                                        _p: [0, 0, if *splits > 1 { *splits as u32 } else { 0 }],
                                    },
                                    4,
                                );
                                e.buf(rb.id, rb.offset_bytes, 5);
                                if *swap {
                                    e.dispatch((rows / tm * splits, n_out / tn), *threads);
                                } else {
                                    e.dispatch((n_out / tn, rows / tm * splits), *threads);
                                }
                            };
                            let reps = 2 * copies;
                            if warm {
                                let t_warm = std::time::Instant::now();
                                while t_warm.elapsed().as_millis() < 200 {
                                    timed(&be, |e| (0..reps).for_each(|r| enc(e, r % copies, 1)));
                                }
                                warm = false;
                            }
                            let g = timed(&be, |e| (0..reps).for_each(|r| enc(e, r % copies, 1)));
                            best[pi] = best[pi].min(g / reps as f64);
                            if pi == 0 {
                                timed(&be, |e| enc(e, 0, 0));
                            } else if errs[pi].is_empty() {
                                timed(&be, |e| enc(e, 0, 1));
                                let (a, b) = (&ys[0][..t * n_out], &ys[1][..]);
                                let rows = t.next_multiple_of(*tm);
                                let (mut d, mut m) = (0f32, 0f32);
                                for (i, x) in a.iter().enumerate() {
                                    let y: f32 = (0..*splits).map(|s| b[s * rows * n_out + i]).sum();
                                    d = d.max((x - y).abs());
                                    m = m.max(x.abs());
                                }
                                errs[pi] = if d / m > 0.0 { format!("(d {:.1e})", d / m) } else { " ".into() };
                            }
                        }
                    }
                    for (pi, (name, tm, tn, .., splits)) in pipes.iter().enumerate() {
                        let tf = 2.0 * (n_out * n_in * t) as f64 / best[pi] / 1e12;
                        let _ = write!(line, " {name}/{tm}x{tn}/{splits}: {tf:5.1}{}", errs[pi].trim_end());
                    }
                    println!("{line}");
                }
            }
        }
    }
}
