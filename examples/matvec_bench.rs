//! Times decode matmuls (random weights) the way a decode step streams them: a ring of
//! copies larger than the caches, cycled, so every call reads its weights from memory:
//! `cargo run --release --example matvec_bench -- [TYPE] [THREADS,..] [N_OUTxN_IN,..] [MB]`
//! (defaults Q8_0, 8 threads, Llama 3.2 1B's shapes, a 1 GB ring). Prints us per call and GB/s,
//! and the cost of an empty parallel region. `STREAM=1`: plain streaming reads of the ring
//! instead, in parallel regions of `REGION_KB` split into blocks of `BLOCK_KB` (the machine's
//! read bandwidth for a given split). `X4=1`: the same ring interleaved four rows at a time
//! (`oxinfer::ggml::repack`) too, timed alternately with the plain one. `Q8K=ab`: each with the
//! K-quants' activations per 32 and per 256 (`oxinfer::quant::set_act_q8k`), alternated.
//! Use `bf16`, `OXQ8` or `OXQ4` as TYPE for native checkpoint matrices.
//! `MLX4` times native affine Q4, including the per-group offset
//! correction. Set `GROUP=N` to choose the group size (default 64, or
//! 32 when the input width is only divisible by 32).
//! Set `ROWS=N` for N input tokens per call (default 1), e.g.
//! `ROWS=4 cargo run --release --example matvec_bench -- OXQ4 1 4096x4096 128`.
//! Bandwidth counts the matrix bytes once per call.

#[path = "common/affine.rs"]
mod affine;

use oxinfer::ggml::{GgmlType, GgufMatrix, random_blocks};
use oxinfer::kernels::{QMat, matmul_quant_multi};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let kind_name = args.next().unwrap_or_else(|| "Q8_0".into());
    let threads: Vec<usize> = args
        .next()
        .unwrap_or_else(|| "8".into())
        .split(',')
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let shapes: Vec<(usize, usize)> = args
        .next()
        .unwrap_or_else(|| "2048x2048,512x2048,8192x2048,2048x8192".into())
        .split(',')
        .map(|s| {
            let (a, b) = s.split_once('x').ok_or_else(|| anyhow::anyhow!("expected NOUTxNIN, got {s}"))?;
            Ok((a.parse()?, b.parse()?))
        })
        .collect::<anyhow::Result<_>>()?;
    let ring_mb: usize = args.next().map_or(Ok(1024), |s| s.parse())?;
    let t: usize = std::env::var("ROWS").map_or(Ok(1), |v| v.parse())?;
    anyhow::ensure!(
        t > 0 && ring_mb > 0 && threads.iter().all(|&v| v > 0),
        "rows, ring and thread counts must be positive"
    );
    anyhow::ensure!(shapes.iter().all(|&(a, b)| a > 0 && b > 0), "matrix dimensions must be positive");
    if kind_name.eq_ignore_ascii_case("bf16") {
        return bf16(&threads, &shapes, ring_mb, t);
    }
    if std::env::var_os("STREAM").is_some() {
        // Plain streaming reads (sum of u64 words) over a 1 GB buffer, split among the threads.
        let buf: Vec<u64> = (0..(ring_mb << 17)).map(|i| i as u64).collect();
        for &th in &threads {
            oxinfer::pool::init(th);
            // Regions of REGION_KB (default: all of it), each split into blocks of BLOCK_KB.
            let e = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            let region = (e("REGION_KB", buf.len() / 128) * 128).min(buf.len());
            let chunk = (e("BLOCK_KB", 0) * 128).max(1);
            let chunk = if e("BLOCK_KB", 0) == 0 { region.div_ceil(th * 16) } else { chunk };
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = Instant::now();
                for r in buf.chunks(region) {
                    oxinfer::pool::run(r.len().div_ceil(chunk), &|i| {
                        let s: u64 = r[i * chunk..((i + 1) * chunk).min(r.len())]
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .fold(0u64, |a, c| a ^ c[0] ^ c[1] ^ c[2] ^ c[3] ^ c[4] ^ c[5] ^ c[6] ^ c[7]);
                        std::hint::black_box(s);
                    });
                }
                best = best.min(t0.elapsed().as_secs_f64());
            }
            println!("{th} threads: stream {:.1} GB/s", (buf.len() * 8) as f64 / best / 1e9);
        }
        return Ok(());
    }
    let mlx = kind_name.eq_ignore_ascii_case("MLX4");
    let native = mlx || kind_name.eq_ignore_ascii_case("OXQ8") || kind_name.eq_ignore_ascii_case("OXQ4");
    let kind = GgmlType::ALL
        .into_iter()
        .chain([GgmlType::NVFP4])
        .find(|k| k.name().eq_ignore_ascii_case(&kind_name));
    anyhow::ensure!(native || kind.is_some(), "unknown type {kind_name}");
    for &th in &threads {
        oxinfer::pool::init(th);
        // Empty regions.
        let n = 20000;
        let t0 = Instant::now();
        for _ in 0..n {
            oxinfer::pool::run(th * 4, &|_| {});
        }
        println!("{th} threads: empty region {:.2} us", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        for &(n_out, n_in) in &shapes {
            if native {
                anyhow::ensure!(
                    n_in.is_multiple_of(oxinfer::quant::QBLOCK),
                    "native widths must be multiples of {}",
                    oxinfer::quant::QBLOCK
                );
                if mlx {
                    let group = affine::group(n_in)?;
                    let mut seed = 1;
                    time_native(&format!("MLX4/g{group}"), ring_mb, t, || {
                        affine::Sample::new(n_out, n_in, group, &mut seed).repack()
                    });
                } else if kind_name.eq_ignore_ascii_case("OXQ4") {
                    native_ring(&kind_name, n_out, n_in, ring_mb, t, oxinfer::quant::quantize_q4_f32);
                } else {
                    native_ring(&kind_name, n_out, n_in, ring_mb, t, oxinfer::quant::quantize_f32);
                }
                continue;
            }
            let kind = kind.unwrap();
            let mut seed = 1u64;
            let one = GgufMatrix::from_bytes(kind, &random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed), n_out, n_in)?;
            let copies = (ring_mb << 20).div_ceil(one.bytes()).max(2);
            let ring: Vec<GgufMatrix> = (0..copies)
                .map(|i| {
                    let mut s = i as u64 + 2;
                    GgufMatrix::from_bytes(kind, &random_blocks(kind, n_out * n_in / kind.block_size(), &mut s), n_out, n_in).unwrap()
                })
                .collect();
            let x4 = std::env::var("X4").is_ok_and(|v| v == "1") && oxinfer::ggml::can_interleave(kind, n_out, n_in);
            let ring4: Vec<GgufMatrix> = if x4 {
                ring.iter().map(|m| m.to_interleaved().unwrap()).collect()
            } else {
                Vec::new()
            };
            let rings: Vec<(&str, &[GgufMatrix])> = if x4 {
                vec![("plain", &ring[..]), ("x4", &ring4[..])]
            } else {
                vec![("", &ring[..])]
            };
            // `Q8K=ab`: each ring with the K-quants' activations per 32 and per 256, alternated.
            let ab = std::env::var("Q8K").is_ok_and(|v| v == "ab");
            let modes: &[(Option<bool>, &str)] = if ab {
                &[(Some(false), "/q32"), (Some(true), "/q8k")]
            } else {
                &[(None, "")]
            };
            let rings: Vec<(String, &[GgufMatrix], Option<bool>)> = rings
                .iter()
                .flat_map(|(name, r)| modes.iter().map(move |(q, s)| (format!("{name}{s}"), *r, *q)))
                .collect();
            time_rings(&kind_name, &rings, t);
        }
    }
    Ok(())
}

fn native_ring<M: QMat>(name: &str, n_out: usize, n_in: usize, ring_mb: usize, t: usize, make: fn(&[f32], usize, usize) -> M) {
    let mut seed = 1u64;
    let matrix = || {
        let w: Vec<_> = (0..n_out * n_in)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 40) as f32 / 8_388_608.0 - 1.0
            })
            .collect();
        make(&w, n_out, n_in)
    };
    time_native(name, ring_mb, t, matrix);
}

fn time_native<M: QMat>(name: &str, ring_mb: usize, t: usize, mut matrix: impl FnMut() -> M) {
    let mut ring = vec![matrix()];
    let copies = (ring_mb << 20).div_ceil(ring[0].bytes()).max(2);
    ring.extend((1..copies).map(|_| matrix()));
    time_rings(name, &[(String::new(), &ring, None)], t);
}

fn time_rings<M: QMat>(kind_name: &str, rings: &[(String, &[M], Option<bool>)], t: usize) {
    let one = &rings[0].1[0];
    let (n_out, n_in) = (one.n_out(), one.n_in());
    let x: Vec<f32> = (0..t * n_in).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
    let mut y = vec![0f32; t * n_out];
    let mut times = vec![[0.0; 5]; rings.len()];
    for pass in 0..=5 {
        for (measurements, (_, r, q)) in times.iter_mut().zip(rings) {
            oxinfer::quant::set_act_q8k(*q);
            let t0 = Instant::now();
            for m in r.iter() {
                matmul_quant_multi(&mut [(m, &mut y[..])], &x, t);
            }
            if pass > 0 {
                measurements[pass - 1] = t0.elapsed().as_secs_f64() / r.len() as f64;
            }
        }
    }
    let rows = if t == 1 { String::new() } else { format!(" x{t}") };
    for (measurements, (name, _, _)) in times.iter_mut().zip(rings) {
        measurements.sort_by(f64::total_cmp);
        let bytes = one.bytes() as f64;
        let (best, med) = (measurements[0], measurements[2]);
        println!(
            "  {kind_name} {name} {n_out}x{n_in}{rows} ({:.1} MB): {:7.1} us  {:6.1} GB/s, median {:7.1} us {:6.1} GB/s",
            bytes / 1e6,
            best * 1e6,
            bytes / best / 1e9,
            med * 1e6,
            bytes / med / 1e9
        );
    }
}

/// bf16 matrices through the native bf16 kernels, `ROWS` tokens per call: the best and the
/// median of six passes over the ring.
fn bf16(threads: &[usize], shapes: &[(usize, usize)], ring_mb: usize, t: usize) -> anyhow::Result<()> {
    for &th in threads {
        oxinfer::pool::init(th);
        for &(n_out, n_in) in shapes {
            let bytes = n_out * n_in * 2;
            let copies = (ring_mb << 20).div_ceil(bytes).max(2);
            let ring: Vec<Vec<u16>> = (0..copies)
                .map(|c| {
                    (0..n_out * n_in)
                        .map(|i| half::bf16::from_f32((((i * 7 + c * 131) % 1999) as f32 - 999.0) / 1000.0).to_bits())
                        .collect()
                })
                .collect();
            let x: Vec<f32> = (0..t * n_in).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
            let mut y = vec![0f32; t * n_out];
            let mut times = Vec::new();
            for pass in 0..7 {
                let t0 = Instant::now();
                for w in &ring {
                    oxinfer::kernels::matmul(w, n_out, n_in, &x, t, &mut y);
                }
                if pass > 0 {
                    times.push(t0.elapsed().as_secs_f64() / copies as f64);
                }
            }
            times.sort_by(f64::total_cmp);
            let (best, med) = (times[0], times[times.len() / 2]);
            println!(
                "  {th} threads bf16 {n_out}x{n_in} x{t} ({:.1} MB): best {:7.1} us {:6.1} GB/s, median {:7.1} us {:6.1} GB/s",
                bytes as f64 / 1e6,
                best * 1e6,
                bytes as f64 / best / 1e9,
                med * 1e6,
                bytes as f64 / med / 1e9
            );
        }
    }
    Ok(())
}
