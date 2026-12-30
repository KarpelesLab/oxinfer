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
//! `MLX4` includes the native affine Q4 group offsets. Set `GROUP` to
//! choose their interval. `EXPAND=1` also times single-threaded expansion
//! of 8×512 weight tiles, independently of the prompt product.
//! `GEMMS=f32,int8` selects those two products. `ROUNDS` sets the pass count.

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
        } else {
            let kind = GgmlType::ALL
                .into_iter()
                .chain([GgmlType::NVFP4])
                .find(|k| k.name().eq_ignore_ascii_case(name))
                .ok_or_else(|| anyhow::anyhow!("unknown type {name}"))?;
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

fn bench<M: QMat>(m: &M, t: usize, rounds: usize, expand: bool) -> ([f64; 7], Option<f64>) {
    let n_in = m.n_in();
    let x: Vec<f32> = (0..t * n_in).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
    let mut y = vec![0f32; t * m.n_out()];
    let mut best = [f64::MAX; 7];
    let only = std::env::var("GEMMS").ok();
    for _ in 0..rounds {
        for (i, g) in [
            PrefillGemm::Sme,
            PrefillGemm::Hybrid,
            PrefillGemm::Int8x2,
            PrefillGemm::F32,
            PrefillGemm::Int8,
            PrefillGemm::Fast,
            PrefillGemm::Int8x3,
        ]
        .into_iter()
        .enumerate()
        {
            if only
                .as_ref()
                .is_some_and(|o| !o.split(',').any(|o| o.eq_ignore_ascii_case(&format!("{g:?}"))))
            {
                continue;
            }
            set_prefill_gemm(g);
            let t0 = Instant::now();
            matmul_quant_multi(&mut [(m, &mut y[..])], &x, t);
            best[i] = best[i].min(t0.elapsed().as_secs_f64());
        }
    }
    (best, if expand { expansion(m, rounds) } else { None })
}
