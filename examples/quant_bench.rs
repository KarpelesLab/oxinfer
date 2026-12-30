//! Times native q8 and q4 conversion, MLX and Glimmer repacking, and activation quantization
//! in groups of 32. Includes allocation and release of the output.
//!
//! ```text
//! cargo run --release --example quant_bench -- [THREADS] [ROWS] [COLUMNS] [REPS]
//! ```
//!
//! Defaults to one thread, 2048 × 4096, seven runs. On x86-64 set
//! `OXINFER_SIMD=scalar` to compare with the portable implementation.
//! `GROUP` controls the MLX and packed Q4 group size, default 64 for
//! multiples of 64 and 32 for other valid widths.

#[path = "common/affine.rs"]
mod affine;

use anyhow::{Context, Result, ensure};
use oxinfer::quant::{self, QBLOCK};
use std::hint::black_box;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut next = |default: usize| args.next().map_or(Ok(default), |s| s.parse::<usize>());
    let (threads, rows, cols, reps) = (next(1)?, next(2048)?, next(4096)?, next(7)?);
    ensure!(threads > 0 && rows > 0 && cols > 0 && reps > 0, "arguments must be positive");
    ensure!(cols.is_multiple_of(QBLOCK), "columns must be a multiple of {QBLOCK}");
    let group = affine::group(cols)?;
    let n = rows.checked_mul(cols).context("matrix too large")?;
    oxinfer::pool::init(threads);
    quant::set_act_q8k(Some(false));
    let mut seed = 1u64;
    let w: Vec<f32> = (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / 8_388_608.0 - 1.0
        })
        .collect();
    let bf16: Vec<_> = w.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect();
    let mlx = affine::Sample::new(rows, cols, group, &mut seed);
    let packed: Vec<_> = mlx.words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let scales: Vec<_> = w[..n / group]
        .iter()
        .map(|v| half::f16::from_f32(0.01 + 0.05 * v.abs()).to_bits())
        .collect();
    let offsets: Vec<_> = w[..n / group].iter().map(|v| half::f16::from_f32(-8.0 + v).to_bits()).collect();
    let names = [
        "bf16 → q8",
        "bf16 → q4",
        "f32 → q8",
        "f32 → q4",
        "activation",
        "MLX Q4",
        "packed Q4",
    ];
    let mut times = names.map(|_| Vec::with_capacity(reps));
    for pass in 0..=reps {
        for (i, measurements) in times.iter_mut().enumerate() {
            let t0 = Instant::now();
            match i {
                0 => drop(black_box(quant::quantize_bf16(&bf16, rows, cols))),
                1 => drop(black_box(quant::quantize_q4(&bf16, rows, cols))),
                2 => drop(black_box(quant::quantize_f32(&w, rows, cols))),
                3 => drop(black_box(quant::quantize_q4_f32(&w, rows, cols))),
                4 => drop(black_box(quant::quantize_act(&w, rows, cols))),
                5 => drop(black_box(mlx.repack())),
                _ => drop(black_box(quant::from_packed_q4(&packed, &scales, &offsets, rows, cols, group))),
            }
            if pass != 0 {
                measurements.push(t0.elapsed().as_secs_f64());
            }
        }
    }
    println!("{rows} × {cols}, {threads} threads, {reps} passes, affine group {group}");
    for (name, mut t) in names.into_iter().zip(times) {
        t.sort_by(f64::total_cmp);
        let med = (t[(reps - 1) / 2] + t[reps / 2]) / 2.0;
        println!(
            "{name:10} median {:8.2} ms ({:6.2} Gvalues/s), best {:8.2} ms",
            med * 1e3,
            n as f64 / med / 1e9,
            t[0] * 1e3
        );
    }
    Ok(())
}
