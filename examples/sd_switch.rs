//! Compare fixed and selectable SD adapters on the same prompt, device and seed.
//! `cargo run --release --example sd_switch -- SD_DIR FIRST[:SCALE] SECOND[:SCALE] [cpu|cuda|metal|auto] [SIDE] [RUNS]`
//! Use local safetensors files. For slow models start with a small side and one run.

use anyhow::{Context, Result, ensure};
use oxinfer::platform::DevicePref;
use oxinfer::sd::{Pipeline, adapters::AdapterPipeline, lora::LoraSpec};
use std::path::Path;
use std::time::Instant;

fn generate(pipe: &Pipeline, side: usize) -> Result<Vec<u8>> {
    let mut p = pipe.params("A mountain lake with pine trees, early morning light");
    (p.seed, p.width, p.height, p.steps, p.guidance) = (51, side, side, 1, 1.);
    let start = Instant::now();
    let (image, t) = pipe.generate(&p, &mut |_, _| {})?;
    println!(
        "generate {:.2} ms (text {:.2}, denoise {:.2}, VAE {:.2})",
        start.elapsed().as_secs_f64() * 1e3,
        t.text * 1e3,
        t.denoise * 1e3,
        t.decode * 1e3
    );
    Ok(image.rgb)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (3..=6).contains(&args.len()),
        "usage: sd_switch SD_DIR FIRST[:SCALE] SECOND[:SCALE] [DEVICE] [SIDE] [RUNS]"
    );
    let dir = Path::new(&args[0]);
    let first = LoraSpec::parse(&args[1])?;
    let second = LoraSpec::parse(&args[2])?;
    let device = DevicePref::parse(args.get(3).map_or("auto", String::as_str)).context("unknown device")?;
    let side = args.get(4).map_or(Ok(512), |s| s.parse::<usize>())?;
    let runs = args.get(5).map_or(Ok(3), |s| s.parse::<usize>())?;
    ensure!(
        runs > 0 && (64..=4096).contains(&side),
        "expected positive runs and a side of 64 to 4096"
    );
    oxinfer::gpu::init(&oxinfer::platform::detect(), device)?;
    let start = Instant::now();
    let a = std::slice::from_ref(&first);
    let b = std::slice::from_ref(&second);
    let fixed = Pipeline::load_with_loras(dir, a, &mut |line| eprintln!("{line}"))?;
    println!("fixed load {:.2} ms", start.elapsed().as_secs_f64() * 1e3);
    let reference = generate(&fixed, side)?;
    for _ in 0..runs {
        print!("fixed warm ");
        generate(&fixed, side)?;
    }
    drop(fixed);
    let start = Instant::now();
    let mut pipe = AdapterPipeline::load(dir, &[], 2, &mut |_| {})?;
    println!("base load {:.2} ms", start.elapsed().as_secs_f64() * 1e3);
    let plain = generate(pipe.base(), side)?;
    let mut run = |label: &str, specs: &[LoraSpec]| {
        let start = Instant::now();
        pipe.with_loras(specs, &mut |line| eprintln!("{line}"), |active| {
            print!("{label} select {:.3} ms, ", start.elapsed().as_secs_f64() * 1e3);
            generate(active, side)
        })
    };
    let actual = run("A cold", a)?;
    ensure!(actual == reference, "fixed and selected A differ");
    let other = run("B cold", b)?;
    for _ in 0..runs {
        ensure!(run("A warm", a)? == reference, "A changed after switching");
        ensure!(run("B warm", b)? == other, "B changed after switching");
    }
    ensure!(run("base", &[])? == plain, "base changed after switching");
    println!("fixed, selected, switched and restored outputs agree");
    Ok(())
}
