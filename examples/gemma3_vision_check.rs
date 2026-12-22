//! Compares Gemma 3 with an image, run by oxinfer, with reference outputs (as written by
//! `tools/ref_gemma3_vision.py`: `ids`, `pixels`, `soft`, `logits` (the last N positions or
//! all), `logits_causal`, and optionally `gen` / `decode_logits`):
//!
//! ```text
//! gemma3_vision_check MODEL REF.safetensors IMAGE [--mmproj FILE] [--quant bf16|q8|q4] [--cpu]
//!                     [--pan-and-scan] [--prompt TEXT]
//! gemma3_vision_check --write-tiny DIR [--layout google|hf] [--gguf FILE] [--mmproj FILE]
//! gemma3_vision_check --time MODEL IMAGE [--mmproj FILE] [--cpu]
//! gemma3_vision_check --layers MODEL IMAGE [--mmproj FILE]
//! ```
//!
//! MODEL: a release folder or a GGUF file (its `mmproj` beside it or given). Prints the pixel
//! and soft-token differences, then for the prompt's logits the largest difference, the mean KL
//! divergence and the agreement of the top token against the reference and against its causal
//! variant (which a reader without the image blocks' bidirectional attention would match), and
//! the same for the greedy tokens fed one at a time. Our prompt (the chat format's first turn with
//! the image's placeholders and TEXT, "Describe this image." by default) is compared with the
//! reference's ids. `--pan-and-scan` as the reference script's: the image and its crops. `--write-tiny` writes the tiny random
//! multimodal checkpoint of `oxinfer::gemma3_tiny` in either layout, its text model as a GGUF
//! file and its tower as an `mmproj` file. `--time` times the tower alone: one image three
//! times, then 1, 2 and 4 copies of it in one call (`encode_many`), each copy against the image
//! alone, and the soft tokens' largest difference from the tower layer by layer
//! (`OXINFER_SD_UNET_GPU=0`: that path for all). `--layers` compares the tower's hidden states
//! layer by layer (`Gemma3Vision::trace`) on the device, with its default products and with
//! float32 ones, against the CPU's.

use anyhow::{Context, Result};
use oxinfer::safetensors::{ModelFiles, SafeTensors};
use std::path::{Path, PathBuf};

#[global_allocator]
static ALLOC: oxinfer::huge_alloc::HugeAlloc = oxinfer::huge_alloc::HugeAlloc;

fn f32s(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    Ok(st.bytes(name)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn i64s(st: &SafeTensors, name: &str) -> Result<Vec<u32>> {
    Ok(st
        .bytes(name)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c) as u32)
        .collect())
}

/// Max |a - b|, KL(softmax(b) || softmax(a)), whether the argmaxes agree.
fn compare(a: &[f32], b: &[f32]) -> (f32, f64, bool) {
    let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (la, lb) = (lse(a), lse(b));
    let kl = b
        .iter()
        .zip(a)
        .map(|(&y, &x)| {
            let pb = (y as f64 - lb).exp();
            pb * ((y as f64 - lb) - (x as f64 - la))
        })
        .sum::<f64>();
    let am = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
    (max, kl, am(a) == am(b))
}

fn report(what: &str, ours: &[f32], refs: &[f32], vocab: usize) {
    let n = refs.len() / vocab;
    let (mut max, mut kl, mut same) = (0f32, 0f64, 0);
    for i in 0..n {
        let (m, k, s) = compare(&ours[i * vocab..(i + 1) * vocab], &refs[i * vocab..(i + 1) * vocab]);
        max = max.max(m);
        kl += k;
        same += s as usize;
    }
    let scale = refs.iter().fold(0f32, |a, b| a.max(b.abs()));
    println!(
        "{what}: {n} positions, max logit diff {max:.3e} (logits up to {scale:.1}), mean KL {:.3e}, same top-1 {same}/{n}",
        kl / n as f64
    );
}

fn max_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    (d, b.iter().fold(0f32, |m, v| m.max(v.abs())))
}

fn write_tiny(mut args: impl Iterator<Item = String>) -> Result<()> {
    use oxinfer::gemma3_tiny as tiny;
    let dir = PathBuf::from(args.next().context("--write-tiny DIR")?);
    let (mut layout, mut gguf, mut mmproj) = (tiny::Layout::Google, None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--layout" => {
                layout = match args.next().as_deref() {
                    Some("hf") => tiny::Layout::Hf,
                    Some("google") => tiny::Layout::Google,
                    o => anyhow::bail!("--layout google|hf, not {o:?}"),
                }
            }
            "--gguf" => gguf = args.next(),
            "--mmproj" => mmproj = args.next(),
            o => anyhow::bail!("unknown argument {o}"),
        }
    }
    tiny::write_mm(&dir, &tiny::config_mm(serde_json::json!({})), layout)?;
    eprintln!("[wrote {}]", dir.display());
    if let Some(f) = gguf {
        tiny::write_gguf(&dir, Path::new(&f), &|_, _| None)?;
        eprintln!("[wrote {f}]");
    }
    if let Some(f) = mmproj {
        tiny::write_mmproj(&dir, Path::new(&f))?;
        eprintln!("[wrote {f}]");
    }
    Ok(())
}

fn time_tower(mut args: impl Iterator<Item = String>) -> Result<()> {
    use oxinfer::gemma3_vision::{Gemma3Vision, Gemma3VisionConfig, open_mmproj};
    let model = oxinfer::engine::resolve_model(&args.next().context("--time MODEL")?, None)?;
    let image = PathBuf::from(args.next().context("IMAGE")?);
    let (mut mmproj, mut cpu) = (oxinfer::pixtral::Mmproj::Auto, false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--mmproj" => mmproj = oxinfer::pixtral::Mmproj::File(args.next().context("--mmproj FILE")?.into()),
            "--cpu" => cpu = true,
            o => anyhow::bail!("unknown argument {o}"),
        }
    }
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let (vc, side) = Gemma3VisionConfig::load_with(&model, &mmproj)?.context("no Gemma 3 tower")?;
    let side = side.map(|p| open_mmproj(&p)).transpose()?;
    let files = ModelFiles::open(&model, true)?;
    let h = oxinfer::config::TextConfig::load(&model)?.hidden_size;
    let tower = Gemma3Vision::load(vc, side.as_ref().unwrap_or(&files), h)?;
    let img = oxinfer::media::Media::new().load_image(&image)?;
    let px = tower.preprocess(&img.data, img.width, img.height)?;
    let mut alone = Vec::new();
    for i in 0..3 {
        let t = std::time::Instant::now();
        alone = tower.encode(&px);
        println!("tower, pass {}: {:.3}s", i + 1, t.elapsed().as_secs_f64());
    }
    for k in [1, 2, 4] {
        let imgs = vec![&px; k];
        let t = std::time::Instant::now();
        let many = tower.encode_many(&imgs);
        let secs = t.elapsed().as_secs_f64();
        let same = many.iter().all(|m| *m == alone);
        println!(
            "tower, {k} images in one call: {secs:.3}s ({:.3}s an image), each the image alone: {same}",
            secs / k as f64
        );
    }
    // SAFETY (of the test's own process): the variable is read when a session is made, by the
    // tower loaded below.
    unsafe { std::env::set_var("OXINFER_SD_UNET_GPU", "0") };
    let host = Gemma3Vision::load(tower.cfg.clone(), side.as_ref().unwrap_or(&files), h)?;
    let t = std::time::Instant::now();
    let per_op = host.encode(&px);
    let secs = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    host.encode(&px);
    let (d, top) = max_diff(&alone, &per_op);
    println!(
        "layer by layer: {secs:.3}s, then {:.3}s; soft tokens' largest difference {d:.3e} (values up to {top:.3})",
        t.elapsed().as_secs_f64()
    );
    // (With OXINFER_GPU_PROFILE=1: the device time of each stage of a whole pass.)
    if let Some(s) = oxinfer::gpu::active().and_then(|b| b.stats()) {
        println!("{s}");
    }
    Ok(())
}

/// The tower's hidden states layer by layer on the device (its default products, then float32
/// ones) against the CPU's.
fn layers(mut args: impl Iterator<Item = String>) -> Result<()> {
    use oxinfer::gemma3_vision::{Gemma3Vision, Gemma3VisionConfig, open_mmproj};
    let model = oxinfer::engine::resolve_model(&args.next().context("--layers MODEL")?, None)?;
    let image = PathBuf::from(args.next().context("IMAGE")?);
    let mut mmproj = oxinfer::pixtral::Mmproj::Auto;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--mmproj" => mmproj = oxinfer::pixtral::Mmproj::File(args.next().context("--mmproj FILE")?.into()),
            o => anyhow::bail!("unknown argument {o}"),
        }
    }
    let be = oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
    println!("device: {}", be.map_or("none", |b| b.name()));
    let (vc, side) = Gemma3VisionConfig::load_with(&model, &mmproj)?.context("no Gemma 3 tower")?;
    let side = side.map(|p| open_mmproj(&p)).transpose()?;
    let files = ModelFiles::open(&model, true)?;
    let h = oxinfer::config::TextConfig::load(&model)?.hidden_size;
    let tower = Gemma3Vision::load(vc, side.as_ref().unwrap_or(&files), h)?;
    let img = oxinfer::media::Media::new().load_image(&image)?;
    let px = tower.preprocess(&img.data, img.width, img.height)?;
    let cpu = oxinfer::gpu::on_cpu(|| tower.trace(&px));
    let dev = tower.trace(&px);
    let exact = oxinfer::gpu::exact_here(|| tower.trace(&px));
    let last = cpu.len() - 1;
    println!("state | values up to | device: max diff | float32 products: max diff");
    for (i, c) in cpu.iter().enumerate() {
        let name = match i {
            0 => "embeddings".to_string(),
            i if i == last => "soft tokens".to_string(),
            i if i == last - 1 => "last norm".to_string(),
            i => format!("layer {}", i - 1),
        };
        let (d, top) = max_diff(&dev[i], c);
        let (e, _) = max_diff(&exact[i], c);
        println!("{name} | {top:.3} | {d:.3e} | {e:.3e}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let first = args.next().context("usage: see the source")?;
    if first == "--write-tiny" {
        return write_tiny(args);
    }
    if first == "--time" {
        return time_tower(args);
    }
    if first == "--layers" {
        return layers(args);
    }
    let model = oxinfer::engine::resolve_model(&first, None)?;
    let st = SafeTensors::open(Path::new(&args.next().context("REF.safetensors")?), true)?;
    let image = PathBuf::from(args.next().context("IMAGE")?);
    let (mut mmproj, mut quant, mut cpu) = (oxinfer::pixtral::Mmproj::Auto, oxinfer::model::Quant::Bf16, false);
    let (mut pas, mut prompt) = (false, "Describe this image.".to_string());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--pan-and-scan" => pas = true,
            "--prompt" => prompt = args.next().context("--prompt TEXT")?,
            "--mmproj" => mmproj = oxinfer::pixtral::Mmproj::File(args.next().context("--mmproj FILE")?.into()),
            "--cpu" => cpu = true,
            "--quant" => quant = oxinfer::model::Quant::parse(&args.next().context("--quant")?).context("--quant")?,
            o => anyhow::bail!("unknown argument {o}"),
        }
    }
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let files = ModelFiles::open(&model, true)?;
    let cfg = oxinfer::config::TextConfig::load(&model)?;
    let (h, vocab) = (cfg.hidden_size, cfg.vocab_size);
    let m = oxinfer::model::Model::load(cfg, &files, quant)?;

    let images = [image];
    let mut req = oxinfer::mm::MmRequest::new(&model, &images, &[]);
    req.mmproj = mmproj;
    req.pan_and_scan = pas;
    let dump = std::env::temp_dir().join(format!("gemma3-vision-check-{}", std::process::id()));
    req.dump_mm = Some(&dump);
    let t = std::time::Instant::now();
    let (text, feats) = oxinfer::mm::prepare(&req, &files, h)?;
    eprintln!("[tower {:.2}s, {} placeholder bytes]", t.elapsed().as_secs_f64(), text.len());
    let read = |p: String| -> Result<Vec<f32>> {
        let b = std::fs::read(&p)?;
        std::fs::remove_file(&p).ok();
        Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    };
    let patches = read(format!("{}_pixels.bin", dump.display()))?;
    read(format!("{}_image.bin", dump.display()))?;
    // The reference's pixels `[images, 3, s, s]` (the image and its pan-and-scan crops) against
    // the patches (channel, row, column).
    let refpx = f32s(&st, "pixels")?;
    let (vc, _) = oxinfer::gemma3_vision::Gemma3VisionConfig::load_with(&model, &req.mmproj)?.context("no Gemma 3 tower")?;
    let (side, pp) = (vc.patches_per_side(), vc.patch_size);
    let s = side * pp;
    let k = refpx.len() / (3 * s * s);
    anyhow::ensure!(
        k * 3 * s * s == refpx.len() && patches.len() == refpx.len(),
        "the reference has {} pixel values, ours {} ({s} a side)",
        refpx.len(),
        patches.len()
    );
    let mut ours_px = vec![0f32; refpx.len()];
    for (i, patch) in patches.chunks(3 * pp * pp).enumerate() {
        let (img, i) = (i / (side * side), i % (side * side));
        let (r, c) = (i / side, i % side);
        for ch in 0..3 {
            for y in 0..pp {
                for x in 0..pp {
                    ours_px[img * 3 * s * s + (ch * s + r * pp + y) * s + c * pp + x] = patch[(ch * pp + y) * pp + x];
                }
            }
        }
    }
    let (d, top) = max_diff(&ours_px, &refpx);
    println!("pixels: {k} images of {s}x{s}, max diff {d:.3e} (of {top:.2})");
    // The tower alone on the same pixels, twice (the first pass reads and places the weights).
    {
        use oxinfer::gemma3_vision::{Gemma3Image, Gemma3Vision, open_mmproj};
        let side = match &req.mmproj {
            oxinfer::pixtral::Mmproj::File(p) => Some(open_mmproj(p)?),
            _ if oxinfer::gguf::is_gguf(&model) => Some(open_mmproj(&oxinfer::pixtral::mmproj_for(&model).context("no mmproj")?)?),
            _ => None,
        };
        let tower = Gemma3Vision::load(vc.clone(), side.as_ref().unwrap_or(&files), h)?;
        let one = patches.len() / k;
        let img = Gemma3Image {
            patches: patches[..one].to_vec(),
        };
        let times: Vec<String> = (0..2)
            .map(|_| {
                let t = std::time::Instant::now();
                tower.encode(&img);
                format!("{:.3}s", t.elapsed().as_secs_f64())
            })
            .collect();
        println!(
            "tower: {} passes of {} patches: {}",
            times.len(),
            vc.patches_per_side().pow(2),
            times.join(", ")
        );
        // Four images in one call (`encode_many`), each against the image alone.
        let alone = tower.encode(&img);
        let imgs: Vec<Gemma3Image> = (0..4)
            .map(|_| Gemma3Image {
                patches: img.patches.clone(),
            })
            .collect();
        let t = std::time::Instant::now();
        let many = tower.encode_many(&imgs.iter().collect::<Vec<_>>());
        let secs = t.elapsed().as_secs_f64();
        let same = many.iter().all(|m| *m == alone);
        println!("tower: 4 images in one call {secs:.3}s, each the image alone: {same}");
    }
    // Our prompt's ids against the reference's.
    {
        use oxinfer::chat::ChatFormat;
        let tok = oxinfer::engine::load_tokenizer(&model)?;
        let text = oxinfer::chat::Gemma3Chat.first_turn(None, false, &[], &format!("{text}{prompt}"));
        let ours = tok.encode(&text, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let (mut theirs, img) = (i64s(&st, "ids")?, i64s(&st, "image_token")?[0]);
        // (The reference script's processor call adds a `<bos>` before the template's own.)
        if theirs.len() > 1 && theirs[0] == theirs[1] && Some(theirs[0]) == ours.first().copied() {
            theirs.remove(0);
            println!("(the reference's ids start with two <bos>: the template's and its tokenizer's)");
        }
        let ph = feats[0].token_id;
        let same = ours.len() == theirs.len() && ours.iter().zip(&theirs).all(|(&a, &b)| a == b || (a == ph && b == img));
        println!(
            "prompt: {} ids, the reference's {}: {}",
            ours.len(),
            theirs.len(),
            if same { "the same" } else { "DIFFERENT" }
        );
        if !same {
            println!("  ours   {ours:?}\n  theirs {theirs:?}");
        }
    }
    let soft = f32s(&st, "soft")?;
    let (d, top) = max_diff(&feats[0].emb, &soft);
    println!("soft tokens: {} of {}, max diff {d:.3e} (values up to {top:.3})", feats[0].n, h);

    // (The reference's placeholder id is the checkpoint's; a GGUF file's tokenizer may have
    // another: the positions are the reference's, the ids ours.)
    let mut ids = i64s(&st, "ids")?;
    let theirs = i64s(&st, "image_token")?[0];
    let tok = feats[0].token_id;
    let pos: Vec<usize> = ids.iter().enumerate().filter(|(_, t)| **t == theirs).map(|(i, _)| i).collect();
    pos.iter().for_each(|&i| ids[i] = tok);
    anyhow::ensure!(
        pos.len() == feats[0].n,
        "{} placeholders of id {tok} in the reference's ids for {} soft tokens",
        pos.len(),
        feats[0].n
    );
    let mm: Vec<(usize, &[f32])> = pos
        .iter()
        .enumerate()
        .map(|(k, &i)| (i, &feats[0].emb[k * h..(k + 1) * h]))
        .collect();
    let mut sess = m.new_session();
    let t = std::time::Instant::now();
    let hs = m.forward_hidden_mm(&mut sess, &ids, &mm);
    eprintln!("[prompt of {} tokens in {:.2}s]", ids.len(), t.elapsed().as_secs_f64());
    // (The reference's rows may be wider: a release's embedding has rows past its pieces, which
    // a GGUF file drops. The first `v` ids are compared.)
    let refs = f32s(&st, "logits")?;
    let rv = i64s(&st, "vocab").map_or(vocab, |v| v[0] as usize);
    let v = vocab.min(rv);
    let cut = |x: &[f32], w: usize| -> Vec<f32> { x.chunks(w).flat_map(|r| r[..v].to_vec()).collect() };
    let n = refs.len() / rv;
    let logits = cut(&m.logits(&hs[(ids.len() - n) * h..], n), vocab);
    report("prompt", &logits, &cut(&refs, rv), v);
    report("prompt vs causal reference", &logits, &cut(&f32s(&st, "logits_causal")?, rv), v);
    if let Ok(greedy) = i64s(&st, "gen") {
        let dl = f32s(&st, "decode_logits")?;
        let mut ours = logits[(n - 1) * v..].to_vec();
        for &g in &greedy[..greedy.len() - 1] {
            ours.extend(cut(&m.forward(&mut sess, &[g]), vocab));
        }
        report("greedy steps", &ours, &cut(&dl, rv), v);
        let our_gen: Vec<u32> = ours.chunks(v).map(oxinfer::sampler::argmax).collect();
        println!("greedy tokens: reference {greedy:?}, ours {our_gen:?}");
    }
    Ok(())
}
