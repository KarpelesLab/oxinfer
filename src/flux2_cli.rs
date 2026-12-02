//! `oxinfer --model black-forest-labs/FLUX.2-klein-4B -p "..." -o out.png`: FLUX.2 \[klein\] text
//! to image through `oxinfer::flux2`, and reference-image editing with `--init-image` (one or
//! several). The model is a diffusers folder or repo, or a transformer file (GGUF, or a single
//! safetensors file) with the other parts from `--base`.

use crate::Args;
use anyhow::{Context, Result};
use oxinfer::flux2::{Options, Params, Pipeline};
use std::io::Read;
use std::path::PathBuf;
use std::time::Instant;

/// FLUX.2 flags (beyond the shared `--steps`, `--guidance`, `--negative`, `--size`, `--seed`,
/// `--init-image`, `--noise`, `--transformer`, `--text-encoder`, `--vae`, `--base`).
#[derive(Default, Debug)]
pub struct Flux2Args {
    /// `--flux2 KEY=VALUE`: any load option or generation setting by name.
    pub set: Vec<(String, String)>,
}

impl Flux2Args {
    /// Takes `flag` (with its value from `val`) if it is a FLUX.2 flag.
    pub fn parse(&mut self, flag: &str, val: &mut dyn FnMut() -> Result<String>) -> Result<bool> {
        match flag {
            "--flux2" => {
                let v = val()?;
                let (k, x) = v.split_once('=').with_context(|| format!("--flux2 expects KEY=VALUE, got {v:?}"))?;
                self.set.push((k.trim().to_string(), x.trim().to_string()));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

pub const USAGE: &str = "\
FLUX.2 [klein] (black-forest-labs/FLUX.2-klein-4B and its siblings, a FLUX.2 GGUF transformer or\n\
a single-file one such as black-forest-labs/FLUX.2-klein-4B/flux-2-klein-4b.safetensors; see\n\
docs/flux2.md): text to image, and editing (-o, --size, --seed as above):\n\
\x20 --init-image FILE    a reference image the prompt edits or draws from (repeatable; each at\n\
\x20                      most 1024^2 pixels, cropped to multiples of 16)\n\
\x20 --steps N            denoising steps (default 4 for the distilled models, 50 for the base ones)\n\
\x20 --guidance F         base models: classifier-free guidance scale (default 4; 1: off);\n\
\x20                      ignored by the distilled models\n\
\x20 --negative TEXT      base models: the negative prompt (default: empty)\n\
\x20 --size WxH           output size, floored to multiples of 16 (default: the first reference\n\
\x20                      image's size; text to image 1024x1024)\n\
\x20 --quant Q, --text-quant Q   transformer / text-encoder precision: bf16 (default) | q8 | q4\n\
\x20 --transformer SPEC   the transformer from elsewhere (GGUF, single safetensors file)\n\
\x20 --base SPEC          with a transformer file as --model: where the text encoder, VAE and\n\
\x20                      scheduler come from (default black-forest-labs/FLUX.2-klein-4B)\n\
\x20 --text-encoder SPEC, --vae SPEC   those parts from elsewhere\n\
\x20 --noise torch        PyTorch's CPU noise for the seed (diffusers' initial latents)\n\
\x20 --flux2 KEY=VALUE    any FLUX.2 option or setting by name (distilled=0, keep_text_encoder=1)\n";

/// Whether the command line runs FLUX.2: a FLUX.2 diffusers folder or a FLUX.2 transformer file.
pub fn wants(args: &Args) -> bool {
    oxinfer::flux2::is_flux2(&args.model) || oxinfer::flux2::is_flux2_file(&args.model)
}

pub fn run(args: &Args) -> Result<()> {
    if !args.loras.is_empty() {
        anyhow::bail!("--lora: LoRA files are not supported on FLUX.2 models yet");
    }
    if args.strength.is_some() || args.mask.is_some() {
        anyhow::bail!("--strength and --mask are not supported on FLUX.2 models (--init-image gives reference images to edit from)");
    }
    let mut o = {
        let mut v = Options::default();
        v.quant = args.quant;
        v.text_quant = args.flux.text_quant.unwrap_or(oxinfer::model::Quant::Bf16);
        v.transformer = args
            .transformer
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .or(args.flux.transformer.clone());
        v.text_encoder = args.flux.text_encoder.clone();
        v.vae = args.flux.vae.clone();
        v.base = args.flux.base.clone();
        v.device = args.device;
        v.cache_dir = args.cache_dir.clone();
        v
    };
    let mut gen_set = Vec::new();
    for (k, v) in &args.flux2.set {
        if Options::KEYS.contains(&k.as_str()) {
            o.set(k, v)?;
        } else {
            gen_set.push((k.clone(), v.clone()));
        }
    }
    let t0 = Instant::now();
    let mut pipe = Pipeline::load(&args.model.to_string_lossy(), o)?;
    let c = &pipe.transformer().cfg;
    eprintln!(
        "[FLUX.2 {} ({}{}): {} double + {} single blocks of {}, {} | transformer {:.1} GB | loaded in {:.1}s]",
        pipe.dir.display(),
        if pipe.class.is_empty() { "transformer file" } else { &pipe.class },
        if pipe.distilled { ", step-distilled" } else { "" },
        c.num_layers,
        c.num_single_layers,
        c.hidden(),
        if pipe.transformer().layout == oxinfer::flux::transformer::Layout::Bfl {
            "BFL layout"
        } else {
            args.quant.as_str()
        },
        pipe.transformer().weight_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    let prompt = match &args.prompt {
        Some(p) => p.clone(),
        None => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s.trim().to_string()
        }
    };
    let mut p: Params = pipe.params(&prompt);
    if let Some(s) = args.steps {
        p.steps = s;
    }
    if let Some(g) = args.guidance {
        p.guidance = g;
    }
    if !args.negative.is_empty() {
        p.negative = args.negative.clone();
    }
    p.seed = args.seed;
    if let Some((w, h)) = args.size {
        (p.width, p.height) = (w, h);
    }
    if let Some(n) = &args.moss.noise {
        p.set("noise", n)?;
    }
    for (k, v) in &gen_set {
        p.set(k, v)?;
    }
    // The images to edit: every --init-image, or the --image ones.
    let init: &[PathBuf] = if args.init_images.is_empty() {
        &args.images
    } else {
        &args.init_images
    };
    p.references = init.iter().map(|f| crate::flux_cli::load_image(f)).collect::<Result<Vec<_>>>()?;
    let guided = !pipe.distilled && p.guidance > 1.0;
    eprintln!(
        "[{}, {} steps, {}, seed {}{}]",
        match (p.width, p.height) {
            (0, _) | (_, 0) if p.references.is_empty() => "1024x1024".to_string(),
            (0, _) | (_, 0) => "the first reference's size".to_string(),
            (w, h) => format!("{w}x{h}"),
        },
        p.steps,
        if guided {
            format!("guidance {} against {:?}", p.guidance, p.negative)
        } else if pipe.distilled {
            "no guidance (step-distilled)".to_string()
        } else {
            "no guidance".to_string()
        },
        p.seed,
        match p.references.len() {
            0 => String::new(),
            1 => ", 1 reference image".to_string(),
            n => format!(", {n} reference images"),
        }
    );
    if pipe.distilled && (args.guidance.is_some_and(|g| g > 1.0) || !args.negative.is_empty()) {
        eprintln!("[--guidance and --negative are ignored: this model is step-distilled]");
    }
    let mut progress = |i: usize, n: usize| {
        eprint!("\r[step {i}/{n}]");
        true
    };
    let (img, tm) = pipe.generate(&p, &mut progress)?;
    eprintln!();
    let out = args.output.clone().unwrap_or_else(|| PathBuf::from("image.png"));
    std::fs::write(&out, oxinfer::png::encode_rgb(img.width, img.height, &img.rgb)).with_context(|| format!("write {}", out.display()))?;
    eprintln!(
        "[load text encoder {:.1}s, encode {:.1}s{} | denoise {:.1}s ({} passes of {} + {} + {} tokens, {:.2}s each) | decode {:.1}s | {}x{} -> {}]",
        tm.load_text,
        tm.text,
        if p.references.is_empty() {
            String::new()
        } else {
            format!(" | references {:.1}s", tm.encode)
        },
        tm.denoise,
        tm.transformer_calls,
        tm.tokens[0],
        tm.tokens[1],
        tm.tokens[2],
        tm.denoise / tm.transformer_calls.max(1) as f64,
        tm.decode,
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
