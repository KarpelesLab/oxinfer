//! Time one resident GGUF projection, including activation transfers.
//! `cargo run --profile ci --example device_matmul -- vulkan 4096 4096 1,64,256 7 Q4_K,Q6_K`
//! Arguments are the backend, output and input sizes, token counts,
//! repeats, formats and optional host thread count (defaults to physical cores).
//! Replace the token counts with `upload` to time weight preparation alone.
//! Append `_x4` to a format to start from CPU-interleaved storage.
//! Durations are medians after warm-up. Hashes compare repeated runs on
//! one device, since different kernels can use different reduction orders.
use oxinfer::ggml::{GgmlType, GgufMatrix, random_blocks};
use oxinfer::gpu::{Job, WeightRef};
use oxinfer::platform::DevicePref;
use std::time::Instant;

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    (times[(times.len() - 1) / 2] + times[times.len() / 2]) * 0.5
}

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let arg = |i: usize, default| args.get(i).map_or(default, String::as_str);
    let pref = DevicePref::parse(arg(0, "auto")).ok_or_else(|| anyhow::anyhow!("expected auto, metal, cuda or vulkan"))?;
    let n_out: usize = arg(1, "4096").parse()?;
    let n_in: usize = arg(2, "4096").parse()?;
    let lengths = match arg(3, "1,64,256") {
        "upload" => Vec::new(),
        counts => counts.split(',').map(str::parse).collect::<Result<Vec<usize>, _>>()?,
    };
    let repeats: usize = arg(4, "7").parse()?;
    let elements = n_out
        .checked_mul(n_in)
        .filter(|n| *n > 0)
        .ok_or_else(|| anyhow::anyhow!("invalid weight shape"))?;
    anyhow::ensure!(
        repeats > 0 && lengths.iter().all(|&n| n > 0 && n.checked_mul(n_in.max(n_out)).is_some()),
        "invalid repetitions or token count"
    );
    let threads = args
        .get(6)
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or_else(oxinfer::pool::default_threads);
    anyhow::ensure!(threads > 0, "expected a positive host thread count");
    let be = oxinfer::gpu::ensure(pref)?
        .ok_or_else(|| anyhow::anyhow!("no GPU backend available, build with --features gpu and select an installed device"))?;
    oxinfer::pool::configure(threads);
    eprintln!("{} {n_out} x {n_in}, {repeats} repeats, {threads} host threads", be.name());
    let mut ran = false;
    for name in arg(5, "Q4_K,Q5_K,Q6_K,Q8_0,IQ4_XS").split(',') {
        let format = name.strip_suffix("_x4").unwrap_or(name);
        let kind = GgmlType::ALL
            .into_iter()
            .find(|k| k.name().eq_ignore_ascii_case(format))
            .ok_or_else(|| anyhow::anyhow!("unknown format {name}"))?;
        anyhow::ensure!(
            n_in.is_multiple_of(kind.block_size()),
            "{name} needs an input width divisible by {}",
            kind.block_size()
        );
        let mut seed = 323;
        let mut m = GgufMatrix::from_bytes(kind, &random_blocks(kind, elements / kind.block_size(), &mut seed), n_out, n_in)?;
        if format != name {
            anyhow::ensure!(
                oxinfer::ggml::can_interleave(kind, n_out, n_in),
                "cannot interleave {name} at this shape"
            );
            m = m.to_interleaved()?;
        }
        let upload = || be.upload(&WeightRef::Gguf(&m), n_out, n_in);
        let Some(dev) = upload() else {
            eprintln!("skipped {name}: upload declined");
            continue;
        };
        if lengths.is_empty() {
            drop(dev);
            let mut times = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let start = Instant::now();
                let weight = upload();
                times.push(start.elapsed().as_secs_f64() * 1e6);
                anyhow::ensure!(weight.is_some(), "upload declined after warm-up for {name}");
            }
            println!("{name} upload {:.2} us", median(&mut times));
            ran = true;
            continue;
        }
        for &t in &lengths {
            let mut y = vec![0.; n_out * t];
            let x: Vec<_> = (0..n_in * t).map(|i| ((i * 13 % 71) as f32 - 35.) / 35.).collect();
            let mut times = Vec::with_capacity(repeats);
            let mut hash = 0;
            for i in 0..=repeats {
                let start = Instant::now();
                anyhow::ensure!(
                    be.matmul(
                        &x,
                        t,
                        n_in,
                        &mut [Job {
                            w: WeightRef::Gguf(&m),
                            dev: &dev,
                            n_out,
                            y: &mut y
                        }]
                    ),
                    "declined {name} at {t} tokens"
                );
                let secs = start.elapsed().as_secs_f64();
                let mut h = 1u64;
                for &v in &y {
                    anyhow::ensure!(v.is_finite(), "non-finite output for {name} at {t} tokens");
                    h = (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
                }
                if i == 0 {
                    hash = h;
                } else {
                    anyhow::ensure!(hash == h, "output changed for {name} at {t} tokens");
                    times.push(secs * 1e6);
                }
            }
            ran = true;
            println!("{name} {t} {:.2} us {hash:016x}", median(&mut times));
        }
    }
    anyhow::ensure!(ran, "device declined all requested formats");
    Ok(())
}
