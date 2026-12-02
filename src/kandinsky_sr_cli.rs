//! `oxinfer --model kandinskylab/Kandinsky-ImageSR-2.0 --init-image in.png --scale 4 -o out.png`:
//! Kandinsky ImageSR super-resolution (x2, x4) and enhancement (x1) through
//! `oxinfer::kandinsky_sr`.

use crate::Args;
use anyhow::{Context, Result};
use oxinfer::kandinsky_sr::{Options, Params, Pipeline};
use std::path::PathBuf;
use std::time::Instant;

/// Kandinsky ImageSR flags (beyond the shared `--init-image`, `-o`, `--quant`, `--device`).
#[derive(Default, Debug)]
pub struct KsrArgs {
    /// `--scale`, `--creativity`, `--one-step-t`, `--overlap` and `--kandinsky-sr KEY=VALUE`:
    /// load options and settings by name, in the order given.
    pub set: Vec<(String, String)>,
}

impl KsrArgs {
    /// Takes `flag` (with its value from `val`) if it is a Kandinsky ImageSR flag.
    pub fn parse(&mut self, flag: &str, val: &mut dyn FnMut() -> Result<String>) -> Result<bool> {
        let key = match flag {
            "--scale" | "--upscale" => "scale",
            "--creativity" => "creativity",
            "--one-step-t" => "one_step_t",
            "--overlap" => "overlap",
            "--kandinsky-sr" => {
                let v = val()?;
                let (k, x) = v
                    .split_once('=')
                    .with_context(|| format!("--kandinsky-sr expects KEY=VALUE, got {v:?}"))?;
                self.set.push((k.trim().to_string(), x.trim().to_string()));
                return Ok(true);
            }
            _ => return Ok(false),
        };
        self.set.push((key.to_string(), val()?));
        Ok(true)
    }
}

pub const USAGE: &str = "\
Kandinsky ImageSR 2.0 (kandinskylab/Kandinsky-ImageSR-2.0; see docs/kandinsky-sr.md): an image\n\
at 2 or 4 times its size, or enhanced at its own (no prompt, no seed; -o as above):\n\
\x20 --init-image FILE    the image to upscale (one)\n\
\x20 --scale N            1 | 2 | 4 (default 4): the output's size over the input's\n\
\x20 --creativity N       how much the model changes, 0..8 (default: the scale's own timestep,\n\
\x20                      which is level 4)\n\
\x20 --one-step-t F       the timestep itself instead (one the model has tables for)\n\
\x20 --overlap F          how much of a tile the next one overlaps, 0 to under 1 (default 0.25)\n\
\x20 --quant Q            the transformer's precision: bf16 (default) | q8 | q4\n\
\x20 --kandinsky-sr KEY=VALUE   any option or setting by name\n";

/// Whether the command line runs Kandinsky ImageSR: a folder of that pipeline.
pub fn wants(args: &Args) -> bool {
    oxinfer::kandinsky_sr::is_kandinsky_sr(&args.model)
}

pub fn run(args: &Args) -> Result<()> {
    if !args.loras.is_empty() {
        anyhow::bail!("--lora: LoRA files are not supported on Kandinsky ImageSR");
    }
    if args.strength.is_some() || args.mask.is_some() || args.steps.is_some() || args.guidance.is_some() || !args.negative.is_empty() {
        anyhow::bail!(
            "--strength, --mask, --steps, --guidance and --negative do not apply to Kandinsky ImageSR \
             (one pass per tile, no text; --creativity sets how much it changes)"
        );
    }
    if args.size.is_some() {
        anyhow::bail!("--size does not apply to Kandinsky ImageSR: the output is --scale times the input");
    }
    if args.prompt.is_some() {
        eprintln!("[the prompt is ignored: Kandinsky ImageSR takes no text]");
    }
    let mut o = Options::default();
    o.quant = args.quant;
    o.device = args.device;
    o.cache_dir = args.cache_dir.clone();
    let mut settings = Vec::new();
    for (k, v) in &args.ksr.set {
        if Options::KEYS.contains(&k.as_str()) {
            o.set(k, v)?;
        } else {
            settings.push((k, v));
        }
    }
    // The image to upscale: --init-image, or --image.
    let init: &[PathBuf] = if args.init_images.is_empty() {
        &args.images
    } else {
        &args.init_images
    };
    let [file] = init else {
        anyhow::bail!(
            "Kandinsky ImageSR upscales one image: --init-image FILE (got {}), with --scale 1|2|4 and -o OUT.png",
            init.len()
        );
    };
    let image = crate::flux_cli::load_image(file)?;
    let t0 = Instant::now();
    let mut pipe = Pipeline::load(&args.model.to_string_lossy(), o)?;
    let c = &pipe.transformer().cfg;
    eprintln!(
        "[Kandinsky ImageSR {}: {} blocks of {} ({} heads), {} | transformer {:.1} GB | scales {:?}, {}-pixel tiles | loaded in {:.1}s]",
        pipe.dir.display(),
        c.blocks,
        c.model_dim,
        c.heads(),
        args.quant.as_str(),
        pipe.transformer().weight_bytes as f64 / 1e9,
        pipe.scales,
        pipe.tile,
        t0.elapsed().as_secs_f64()
    );
    let mut p: Params = pipe.params();
    for (k, v) in settings {
        p.set(k, v)?;
    }
    let t = pipe.timestep(&p)?;
    eprintln!(
        "[{}x{} x{} -> {}x{}, t = {t}{}, overlap {}]",
        image.width,
        image.height,
        p.scale,
        image.width * p.scale,
        image.height * p.scale,
        match p.creativity {
            Some(level) => format!(" (creativity {level})"),
            None => String::new(),
        },
        p.overlap.unwrap_or(pipe.overlap)
    );
    let t0 = Instant::now();
    let mut progress = |i: usize, n: usize| {
        eprint!("\r[tile {i}/{n}]");
        true
    };
    let (img, tm) = pipe.upscale(&image, &p, &mut progress)?;
    eprintln!();
    let out = args.output.clone().unwrap_or_else(|| PathBuf::from("image.png"));
    std::fs::write(&out, oxinfer::png::encode_rgb(img.width, img.height, &img.rgb)).with_context(|| format!("write {}", out.display()))?;
    let n = tm.tiles.max(1) as f64;
    eprintln!(
        "[{} tile{} of {} tokens in {:.1}s: encode {:.2}s, transformer {:.2}s, decode {:.2}s each | {}x{} -> {}]",
        tm.tiles,
        if tm.tiles == 1 { "" } else { "s" },
        tm.tokens,
        t0.elapsed().as_secs_f64(),
        tm.encode / n,
        tm.transformer / n,
        tm.decode / n,
        img.width,
        img.height,
        out.display()
    );
    if args.profile {
        eprint!("[time by operation]\n{}", oxinfer::sd::ops::timing::report());
        if let Some(s) = oxinfer::gpu::active().and_then(|b| b.stats()) {
            eprintln!("  gpu: {s}");
        }
    }
    Ok(())
}
