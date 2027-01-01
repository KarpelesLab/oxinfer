//! Time the CPU prompt GEMMs with synthetic weights.
//!
//! ```text
//! cargo run --release --example gemm_bench -- [TYPES] [THREADS] [N_OUT] [N_IN] [TOKENS]
//! ```
//!
//! TYPES accepts a list of GGUF formats like `Q8_0,Q4_K`, plus `OXQ8`,
//! `OXQ4` and `MLX4`. Defaults to Q8_0, one thread, 4096 × 4096 and
//! 512 tokens. Prints GOP/s (two per multiply-add) for the best of
//! seven interleaved rounds.
//!
//! Extra formats include `I8` (row scales), `FP8` (128×128 block scales),
//! `MXFP8` (32-column E8M0 scales), `NVFP4_SCALED` (one tensor-wide factor),
//! and LookAtMyQuant's table formats `LM4,LM5,LM6,LM8,RTR1,RTR2,RTR3,RTR4`.
//! To time float prompts over expanded weights, for example:
//!
//! ```text
//! EXPAND=1 GEMMS=f32 cargo run --release --example gemm_bench -- RTR3,LM6,NVFP4_SCALED 1 1024 2048 128
//! ```
//!
//! `MLX4` includes the native affine Q4 group offsets. Set `GROUP` to
//! choose their interval. `EXPAND=1` also times single-threaded expansion
//! of 8×512 weight tiles, independently of the prompt product.
//! `GEMMS=f32,int8` selects those two products. `ROUNDS` sets the pass count.
//!
//! For grouped GGUF products, `EXPERTS=4` builds four independent matrices.
//! TOKENS is then the count per expert. Each selected mode gets a warm-up,
//! interleaved timed rounds, a median throughput and an output hash.
//!
//! ```text
//! EXPERTS=4 GEMMS=f32,int8 ROUNDS=31 cargo run --profile ci --no-default-features --example gemm_bench -- Q4_K,Q6_K 1 512 2048 4
//! ```

#[path = "common/affine.rs"]
mod affine;

use oxinfer::ggml::{GgmlType, GgufMatrix, random_blocks};
use oxinfer::kernels::{PrefillGemm, QMat, matmul_quant_multi, set_prefill_gemm};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let types = args.next().unwrap_or_else(|| "Q8_0".into());
    let threads: usize = args.next().map_or(Ok(1), |t| t.parse())?;
    let n_out: usize = args.next().map_or(Ok(4096), |t| t.parse())?;
    let n_in: usize = args.next().map_or(Ok(4096), |t| t.parse())?;
    let t: usize = args.next().map_or(Ok(512), |t| t.parse())?;
    let rounds: usize = std::env::var("ROUNDS").ok().and_then(|r| r.parse().ok()).unwrap_or(7);
    anyhow::ensure!(
        threads > 0 && n_out > 0 && n_in > 0 && t > 0 && rounds > 0,
        "dimensions, thread and pass counts must be positive"
    );
    let size = n_out.checked_mul(n_in).ok_or_else(|| anyhow::anyhow!("matrix size overflow"))?;
    let experts = std::env::var("EXPERTS").ok().map(|v| v.parse::<usize>()).transpose()?;
    let expand = std::env::var("EXPAND").as_deref() == Ok("1");
    oxinfer::pool::init(threads);
    // As a prompt pass does: the int8 activations' buffers are kept from one call to the next.
    let _scope = oxinfer::kernels::ScratchScope::open();
    let wf = || -> Vec<f32> {
        let mut s = 7u64;
        (0..size)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    };
    for name in types.split(',') {
        let mut seed = 1u64;
        if let Some(count) = experts {
            anyhow::ensure!(count > 0 && !expand, "EXPERTS needs a positive count and EXPAND disabled");
            grouped(gguf_kind(name)?, count, n_out, n_in, t, rounds)?;
            continue;
        }
        let (a, tile) = if name.eq_ignore_ascii_case("mlx4") {
            let sample = affine::Sample::new(n_out, n_in, affine::group(n_in)?, &mut seed);
            bench(&sample.repack(), t, rounds, expand)
        } else if name.eq_ignore_ascii_case("oxq8") || name.eq_ignore_ascii_case("oxq4") {
            anyhow::ensure!(
                n_in.is_multiple_of(oxinfer::quant::QBLOCK),
                "native input width must be a multiple of {}",
                oxinfer::quant::QBLOCK
            );
            if name.eq_ignore_ascii_case("oxq8") {
                bench(&oxinfer::quant::quantize_f32(&wf(), n_out, n_in), t, rounds, expand)
            } else {
                bench(&oxinfer::quant::quantize_q4_f32(&wf(), n_out, n_in), t, rounds, expand)
            }
        } else if let Some(m) = scaled_sample(name, n_out, n_in, &mut seed)? {
            bench(&m, t, rounds, expand)
        } else {
            let kind = gguf_kind(name)?;
            let m = GgufMatrix::from_bytes(kind, &random_blocks(kind, size / kind.block_size(), &mut seed), n_out, n_in)?;
            bench(&m, t, rounds, expand)
        };
        if expand {
            if let Some(seconds) = tile {
                println!(
                    "{name:<8} expand {:7.2} ns/256 weights, one thread",
                    seconds * 1e9 * 256.0 / size as f64
                );
            } else {
                println!("{name:<8} tile expansion unavailable");
            }
        }
        let ops = 2.0 * size as f64 * t as f64 / 1e9;
        let g = |s: f64| ops / s;
        println!(
            "{name:<8} sme {:7.1}  hybrid {:7.1}  int8x2 {:7.1}  f32 {:7.1}  int8 {:7.1}  fast {:7.1}  int8x3 {:7.1} GOP/s",
            g(a[0]),
            g(a[1]),
            g(a[2]),
            g(a[3]),
            g(a[4]),
            g(a[5]),
            g(a[6])
        );
    }
    Ok(())
}

fn expansion<M: QMat>(m: &M, rounds: usize) -> Option<f64> {
    let mut scratch = vec![0f32; 8 * 512];
    let mut best = f64::MAX;
    for _ in 0..rounds {
        let start = Instant::now();
        for k in (0..m.n_in()).step_by(512) {
            let end = (k + 512).min(m.n_in());
            for r in (0..m.n_out()).step_by(8) {
                let last = (r + 8).min(m.n_out());
                let out = &mut scratch[..(end - k) * (last - r)];
                if !m.dequantize_block(r, last, k, end, std::hint::black_box(out)) {
                    return None;
                }
            }
        }
        best = best.min(start.elapsed().as_secs_f64());
    }
    Some(best)
}

fn gguf_kind(name: &str) -> anyhow::Result<GgmlType> {
    GgmlType::ALL
        .into_iter()
        .chain([GgmlType::NVFP4])
        .find(|k| k.name().eq_ignore_ascii_case(name))
        .ok_or_else(|| anyhow::anyhow!("unknown GGUF type {name}"))
}

const MODES: [PrefillGemm; 7] = [
    PrefillGemm::Sme,
    PrefillGemm::Hybrid,
    PrefillGemm::Int8x2,
    PrefillGemm::F32,
    PrefillGemm::Int8,
    PrefillGemm::Fast,
    PrefillGemm::Int8x3,
];

fn selected() -> Vec<(usize, PrefillGemm)> {
    let only = std::env::var("GEMMS").ok();
    MODES
        .into_iter()
        .enumerate()
        .filter(|(_, g)| {
            only.as_ref()
                .is_none_or(|o| o.split(',').any(|o| o.eq_ignore_ascii_case(&format!("{g:?}"))))
        })
        .collect()
}

fn grouped(kind: GgmlType, count: usize, n_out: usize, n_in: usize, t: usize, rounds: usize) -> anyhow::Result<()> {
    use oxinfer::kernels::{matmul_quant_grouped, prefill_kernel};
    let rows = count.checked_mul(t).ok_or_else(|| anyhow::anyhow!("expert row count overflow"))?;
    anyhow::ensure!(rows.checked_mul(n_in.max(n_out)).is_some(), "grouped matrix size overflow");
    let mut seed = 1234;
    let matrices = (0..count)
        .map(|_| {
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            GgufMatrix::from_bytes(kind, &bytes, n_out, n_in)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let ms = matrices.iter().collect::<Vec<_>>();
    let segments = (0..count).map(|i| (i * t, t)).collect::<Vec<_>>();
    let x = (0..rows * n_in)
        .map(|i| (i.wrapping_mul(79459) % 10001) as f32 * 0.0002 - 1.)
        .collect::<Vec<_>>();
    let mut y = vec![0.; rows * n_out];
    let modes = selected();
    anyhow::ensure!(!modes.is_empty(), "no known GEMMS selected");
    let mut samples = MODES.map(|_| Vec::with_capacity(rounds));
    let mut hashes = [0u64; MODES.len()];
    for round in 0..=rounds {
        for &(i, g) in &modes {
            set_prefill_gemm(g);
            let start = Instant::now();
            matmul_quant_grouped(&ms, &segments, &x, &mut y);
            let elapsed = start.elapsed().as_secs_f64();
            let mut hash = 1u64;
            for &v in &y {
                anyhow::ensure!(v.is_finite(), "non-finite output for {kind} {g:?}");
                hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
            }
            if round == 0 {
                hashes[i] = hash;
            } else {
                anyhow::ensure!(hashes[i] == hash, "unstable output for {kind} {g:?} in round {round}");
                samples[i].push(elapsed);
            }
        }
    }
    let ops = 2. * n_out as f64 * n_in as f64 * rows as f64 / 1e9;
    for (i, g) in modes {
        set_prefill_gemm(g);
        samples[i].sort_by(f64::total_cmp);
        let median = (samples[i][(rounds - 1) / 2] + samples[i][rounds / 2]) * 0.5;
        println!(
            "{kind} {n_out}x{n_in} experts {count} tokens {t} {g:?} kernel {:?} median {:.3} ms {:.1} GOP/s hash {:016x}",
            prefill_kernel(),
            1000. * median,
            ops / median,
            hashes[i]
        );
    }
    Ok(())
}

fn bench<M: QMat>(m: &M, t: usize, rounds: usize, expand: bool) -> ([f64; 7], Option<f64>) {
    let n_in = m.n_in();
    let x: Vec<f32> = (0..t * n_in).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
    let mut y = vec![0f32; t * m.n_out()];
    let mut best = [f64::MAX; 7];
    let modes = selected();
    for _ in 0..rounds {
        for &(i, g) in &modes {
            set_prefill_gemm(g);
            let t0 = Instant::now();
            matmul_quant_multi(&mut [(m, &mut y[..])], &x, t);
            best[i] = best[i].min(t0.elapsed().as_secs_f64());
        }
    }
    (best, if expand { expansion(m, rounds) } else { None })
}

/// Synthetic formats that carry scales or a table alongside the packed codes.
fn scaled_sample(name: &str, rows: usize, cols: usize, seed: &mut u64) -> anyhow::Result<Option<GgufMatrix>> {
    use oxinfer::ggml::{BlockScales, GgmlType::*};
    use oxinfer::quant::PageVec;

    let mut next = || {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 32) as u32
    };
    let mut bytes = |n| {
        let mut v = PageVec::<u8>::zeroed(n);
        for x in v.iter_mut() {
            *x = next() as u8;
        }
        v
    };
    let scales = |n| {
        let mut v = PageVec::<f32>::zeroed(n);
        for (i, s) in v.iter_mut().enumerate() {
            *s = (1 + i % 15) as f32 / 1024.0;
        }
        v.into()
    };
    let name = name.to_ascii_uppercase();
    let (kind, count) = match name.as_str() {
        "I8" => return GgufMatrix::i8(bytes(rows * cols).into(), scales(rows), rows, cols).map(Some),
        "FP8" | "MXFP8" => {
            let mut data = bytes(rows * cols);
            for x in data.iter_mut() {
                // Keep E4M3 finite.
                if *x & 127 == 127 {
                    *x -= 1;
                }
            }
            if name == "FP8" {
                let n = rows.div_ceil(128) * cols.div_ceil(128);
                return GgufMatrix::fp8(data.into(), scales(n), rows, cols, (128, 128)).map(Some);
            }
            let mut power = bytes(rows * cols.div_ceil(32));
            for x in power.iter_mut() {
                *x = 119 + *x % 8;
            }
            return GgufMatrix::fp8_e8m0(data.into(), power.into(), rows, cols, (1, 32)).map(Some);
        }
        "NVFP4_SCALED" => {
            anyhow::ensure!(
                cols.is_multiple_of(NVFP4.block_size()),
                "NVFP4 needs a multiple of {} columns",
                NVFP4.block_size()
            );
            let data = random_blocks(NVFP4, rows * cols / NVFP4.block_size(), seed);
            let mut m = GgufMatrix::from_bytes(NVFP4, &data, rows, cols)?;
            m.set_factor(0.125)?;
            return Ok(Some(m));
        }
        "LM4" => (LM4, 16),
        "LM5" => (LM5, 32),
        "LM6" => (LM6, 64),
        "LM8" => (LM8, 256),
        "RTR1" => (RTR1, 4096),
        "RTR2" => (RTR2, 4096),
        "RTR3" => (RTR3, 4096),
        "RTR4" => (RTR4, 4096),
        _ => return Ok(None),
    };
    anyhow::ensure!(cols.is_multiple_of(32), "LookAtMyQuant needs a multiple of 32 columns");
    let mut m = GgufMatrix::new(kind, bytes(rows * kind.row_bytes(cols)).into(), rows, cols)?;
    // These matrices store one scale per row, followed by the shared lookup table.
    let mut table = PageVec::<f32>::zeroed(rows + count);
    for (i, s) in table[..rows].iter_mut().enumerate() {
        *s = (1 + i % 31) as f32 / 32.0;
    }
    for level in table[rows..].iter_mut() {
        *level = (next() % 2001) as f32 / 1000.0 - 1.0;
    }
    m.block_scales = Some(BlockScales {
        s: table.into(),
        e8m0: None,
        rows: 1,
        cols,
    });
    Ok(Some(m))
}

#[test]
fn extra_formats_have_finite_expandable_weights() {
    for name in [
        "I8",
        "FP8",
        "MXFP8",
        "NVFP4_SCALED",
        "LM4",
        "LM5",
        "LM6",
        "LM8",
        "RTR1",
        "RTR2",
        "RTR3",
        "RTR4",
    ] {
        let m = scaled_sample(name, 5, 576, &mut 1).unwrap().unwrap();
        let mut rows = vec![0.0; 5 * 576];
        m.dequantize_rows(0, 5, &mut rows);
        assert!(rows.iter().all(|x| x.is_finite()), "{name}");
        let mut tile = vec![0.0; 3 * 512];
        assert!(m.dequantize_block(1, 4, 64, 576, &mut tile));
        for (a, b) in tile.chunks_exact(512).zip(rows[576..].chunks_exact(576)) {
            assert_eq!(a, &b[64..], "{name}");
        }
    }
    assert!(scaled_sample("rtr1", 1, 33, &mut 1).is_err());
    assert!(scaled_sample("NVFP4_SCALED", 1, 32, &mut 1).is_err());
    assert!(scaled_sample("Q4_K", 1, 256, &mut 1).unwrap().is_none());
}
