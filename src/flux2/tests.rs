//! Tests on the tiny random release ([`super::tiny`]) and on the pipeline's arithmetic.

use super::*;
use crate::flux::sched::FlowMatchEuler;

fn tmp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("oxinfer-flux2-{tag}-{}", std::process::id()))
}

fn options() -> Options {
    Options {
        // Not Auto: the test process must not settle on a GPU other tests do not use.
        device: crate::platform::DevicePref::Cpu,
        ..Options::default()
    }
}

fn check(img: &Image, w: usize, h: usize) {
    assert_eq!((img.width, img.height, img.rgb.len()), (w, h, w * h * 3));
    // Random weights give noise, not a constant image.
    assert!(img.rgb.iter().any(|&v| v != img.rgb[0]));
}

fn reference(w: usize, h: usize) -> RgbImage {
    let data = (0..w * h * 3).map(|i| ((i * 7 + i / (3 * w) * 13) % 251) as u8).collect();
    RgbImage { width: w, height: h, data }
}

/// diffusers' `compute_empirical_mu` at a few points, and the schedules its pipeline ran
/// (`FlowMatchEulerDiscreteScheduler` of FLUX.2-klein-4B, 4 steps, at 256 and 512 pixels).
#[test]
fn schedule_of_the_reference() {
    for (n, steps, want) in [
        (256usize, 4usize, 1.965567161408539),
        (1024, 4, 2.0306897079499455),
        (4096, 50, 2.0233511571292637),
        (4300, 28, 2.170851489658105),
        (4301, 4, 1.18469693),
        (16384, 50, 3.22998634),
    ] {
        let mu = empirical_mu(n, steps);
        assert!((mu - want).abs() < 1e-9, "mu({n}, {steps}) = {mu}, expected {want}");
    }
    let sched = FlowMatchEuler {
        use_dynamic_shifting: true,
        shift: 3.0,
        ..Default::default()
    };
    for (n, want) in [
        (256, [1.0, 0.9553907513618469, 0.8771342635154724, 0.7041116952896118]),
        (1024, [1.0, 0.9580854177474976, 0.8839818835258484, 0.7174965739250183]),
    ] {
        let plan = sched.plan(&flux_sigmas(4), Some(empirical_mu(n, 4))).unwrap();
        assert_eq!(plan.sigmas.len(), 5);
        assert_eq!(plan.sigmas[4], 0.0);
        for (i, w) in want.iter().enumerate() {
            assert!(
                (plan.sigmas[i] as f64 - w).abs() < 2e-7,
                "{n} tokens, sigma {i}: {} vs {w}",
                plan.sigmas[i]
            );
            assert!((plan.timesteps[i] as f64 - 1000.0 * w).abs() < 2e-4);
        }
    }
}

#[test]
fn reference_images_are_cropped_and_bounded() {
    // Multiples of 16 from the centre.
    let r = reference_pixels(&reference(100, 70)).unwrap();
    assert_eq!((r.width, r.height), (96, 64));
    let src = reference(100, 70);
    assert_eq!(r.data[..3], src.data[(3 * 100 + 2) * 3..(3 * 100 + 2) * 3 + 3]);
    // Above 1024^2 pixels: scaled to that area first (`int(side * sqrt(area / pixels))`).
    let r = reference_pixels(&reference(2048, 1024)).unwrap();
    assert_eq!((r.width, r.height), (1440, 720));
    assert!(reference_pixels(&reference(63, 200)).is_err());
    assert!(reference_pixels(&reference(64, 600)).is_err());
    assert!(reference_pixels(&reference(64, 512)).is_ok());
}

#[test]
fn options_and_settings_by_name() {
    let mut o = Options::default();
    for (k, v) in [
        ("quant", "q8"),
        ("text_quant", "q4"),
        ("distilled", "0"),
        ("keep_text_encoder", "yes"),
        ("device", "cpu"),
    ] {
        o.set(k, v).unwrap();
    }
    assert_eq!(
        (o.quant, o.text_quant, o.distilled, o.keep_text_encoder),
        (Quant::Q8, Quant::Q4, Some(false), true)
    );
    assert!(o.set("nope", "1").is_err());
    for k in Options::KEYS {
        assert!(
            !o.set(k, "?").is_err_and(|e| e.to_string().contains("unknown FLUX.2 option")),
            "{k}"
        );
    }
    let mut p = Params {
        prompt: String::new(),
        negative: String::new(),
        width: 0,
        height: 0,
        steps: 4,
        guidance: 1.0,
        seed: 42,
        noise: Noise::Oxinfer,
        references: Vec::new(),
    };
    for (k, v) in [
        ("size", "640x384"),
        ("steps", "8"),
        ("guidance", "3.5"),
        ("seed", "7"),
        ("noise", "torch"),
        ("negative", "blurry"),
    ] {
        p.set(k, v).unwrap();
    }
    assert_eq!(
        (p.width, p.height, p.steps, p.guidance, p.seed, p.noise),
        (640, 384, 8, 3.5, 7, Noise::Torch)
    );
    assert_eq!(p.negative, "blurry");
    assert!(p.set("sampler", "euler").is_err());
    for k in Params::KEYS {
        assert!(
            !p.set(k, "?").is_err_and(|e| e.to_string().contains("unknown FLUX.2 setting")),
            "{k}"
        );
    }
}

/// The tiny release end to end: text to image, an edit with reference images, the padded
/// prompt's masking.
#[test]
fn tiny_flux2_release() {
    let dir = tmp("tiny");
    tiny::write_tiny_release(&dir, true).unwrap();
    assert!(is_flux2(&dir));
    // (FLUX.1's loader leaves the folder to this one.)
    assert!(!crate::flux::is_flux_dir(&dir));
    let res = Pipeline::load(dir.to_str().unwrap(), options()).and_then(|mut p| {
        assert!(p.distilled && p.class == "Flux2KleinPipeline");
        let c = &p.transformer().cfg;
        assert_eq!((c.hidden(), c.in_channels, c.joint_dim, c.guidance_embeds), (64, 16, 96, false));
        let mut prm = p.params("a photo of a cat");
        assert_eq!((prm.steps, prm.guidance, prm.width), (4, 1.0, 0));
        prm.steps = 3;
        (prm.width, prm.height) = (64, 48);
        let mut calls = Vec::new();
        let (img, tm) = p.generate(&prm, &mut |i, n| {
            calls.push((i, n));
            true
        })?;
        check(&img, 64, 48);
        assert_eq!(calls, vec![(1, 3), (2, 3), (3, 3)]);
        assert_eq!((tm.transformer_calls, tm.tokens), (3, [TEXT_TOKENS, 12, 0]));
        // The same seed gives the same image; another seed or noise stream another one.
        let (again, _) = p.generate(&prm, &mut |_, _| true)?;
        assert_eq!(again.rgb, img.rgb);
        prm.noise = Noise::Torch;
        let (torch, _) = p.generate(&prm, &mut |_, _| true)?;
        assert_ne!(torch.rgb, img.rgb);
        prm.noise = Noise::Oxinfer;
        // A distilled model ignores the guidance scale.
        prm.guidance = 5.0;
        let (guided, tm) = p.generate(&prm, &mut |_, _| true)?;
        assert_eq!((guided.rgb == img.rgb, tm.transformer_calls), (true, 3));
        // Stopped by the callback.
        assert!(p.generate(&prm, &mut |_, _| false).is_err());

        // Editing: the references' tokens ride along, the output takes the first one's size.
        let mut edit = p.params("make it night");
        edit.steps = 2;
        edit.references = vec![reference(100, 70), reference(64, 64)];
        let (out, tm) = p.generate(&edit, &mut |_, _| true)?;
        check(&out, 96, 64);
        assert_eq!(tm.tokens, [TEXT_TOKENS, 24, 24 + 16]);
        // The references change the result.
        let mut plain = edit.clone();
        plain.references.clear();
        (plain.width, plain.height) = (96, 64);
        let (no_ref, _) = p.generate(&plain, &mut |_, _| true)?;
        assert_ne!(no_ref.rgb, out.rgb);

        // The conditioning: 512 rows of three layers; the prompt's rows are those of the
        // unpadded prompt, and a padding row is what one padding token at that position gives
        // attending to the prompt alone (no other padding, and not itself: a masked key).
        p.load_text_encoder()?;
        let cond = p.encode_prompt("a cat")?;
        let te = p.text.as_ref().unwrap();
        let h = te.model.cfg.hidden_size;
        assert_eq!(cond.len(), TEXT_TOKENS * 3 * h);
        assert!(cond.iter().all(|v| v.is_finite()));
        let (ids, real) = p.prompt_ids("a cat")?;
        assert_eq!((ids.len(), ids[real - 1] != p.pad_id, ids[real]), (TEXT_TOKENS, true, p.pad_id));
        let capture: Vec<usize> = TEXT_LAYERS.iter().map(|k| k - 1).collect();
        let mut sess = te.model.new_session();
        sess.capture = capture.clone();
        te.model.forward_hidden_mm(&mut sess, &ids[..real], &[]);
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4 * (1.0 + y.abs()));
        for (k, (_, rows)) in sess.captured.iter().enumerate() {
            for i in 0..real {
                assert!(
                    close(&cond[(i * 3 + k) * h..(i * 3 + k + 1) * h], &rows[i * h..(i + 1) * h]),
                    "token {i}, layer {k}"
                );
            }
        }
        for j in [real, real + 5, TEXT_TOKENS - 1] {
            let mut one = sess.clone();
            one.captured.clear();
            let mut pos: Vec<[usize; 3]> = (0..=real).map(|i| [i; 3]).collect();
            pos[real] = [j; 3];
            one.positions = Some(pos);
            one.attend = Some(Box::new(crate::qwen::Attend(vec![Some((0..real as u32).collect())])));
            te.model.forward_hidden_mm(&mut one, &[p.pad_id], &[]);
            for (k, (_, row)) in one.captured.iter().enumerate() {
                assert!(
                    close(&cond[(j * 3 + k) * h..(j * 3 + k + 1) * h], row),
                    "padding token {j}, layer {k}"
                );
            }
        }
        // Without the mask the padding rows differ (the later ones see the earlier ones).
        let mut plain = te.model.new_session();
        plain.capture = capture;
        te.model.forward_hidden_mm(&mut plain, &ids, &[]);
        let last = TEXT_TOKENS - 1;
        assert!(!close(&cond[last * 3 * h..(last * 3 + 1) * h], &plain.captured[0].1[last * h..]));
        Ok(())
    });
    std::fs::remove_dir_all(&dir).ok();
    res.unwrap();
}

/// A base (not distilled) release: classifier-free guidance, two passes per step above 1.
#[test]
fn tiny_flux2_base_guidance() {
    let dir = tmp("base");
    tiny::write_tiny_release(&dir, false).unwrap();
    let res = Pipeline::load(dir.to_str().unwrap(), options()).and_then(|mut p| {
        assert!(!p.distilled);
        let mut prm = p.params("a photo of a cat");
        assert_eq!((prm.steps, prm.guidance), (50, 4.0));
        prm.steps = 2;
        (prm.width, prm.height) = (32, 32);
        let (img, tm) = p.generate(&prm, &mut |_, _| true)?;
        check(&img, 32, 32);
        assert_eq!(tm.transformer_calls, 4);
        prm.negative = "a dog".into();
        let (neg, _) = p.generate(&prm, &mut |_, _| true)?;
        assert_ne!(neg.rgb, img.rgb);
        prm.guidance = 1.0;
        let (plain, tm) = p.generate(&prm, &mut |_, _| true)?;
        assert_eq!(tm.transformer_calls, 2);
        assert_ne!(plain.rgb, img.rgb);
        Ok(())
    });
    // The same folder run as a distilled model by option.
    let forced = Pipeline::load(
        dir.to_str().unwrap(),
        Options {
            distilled: Some(true),
            ..options()
        },
    )
    .map(|p| p.distilled);
    std::fs::remove_dir_all(&dir).ok();
    res.unwrap();
    assert!(forced.unwrap());
}

/// The transformer from a single file, in diffusers' names and in Black Forest Labs': the same
/// weights give the same velocities as the folder's, and the file alone gives its configuration.
#[test]
fn tiny_flux2_transformer_files() {
    let dir = tmp("files");
    tiny::write_tiny_release(&dir, true).unwrap();
    let (bfl, plain, guided) = (
        dir.join("tiny-bfl.safetensors"),
        dir.join("tiny-diffusers.safetensors"),
        dir.join("tiny-guided.safetensors"),
    );
    tiny::write_tiny_transformer(&bfl, true, false).unwrap();
    tiny::write_tiny_transformer(&plain, false, false).unwrap();
    tiny::write_tiny_transformer(&guided, true, true).unwrap();
    let res = (|| -> Result<()> {
        assert!(
            is_flux2_file(&bfl) && is_flux2_file(&plain) && !is_flux2_file(&dir.join("vae").join("diffusion_pytorch_model.safetensors"))
        );
        assert!(!crate::flux::is_flux_safetensors(&plain));
        let folder = Flux2Transformer::load(&dir.join("transformer"), Quant::Bf16)?;
        let (n_txt, lh, lw) = (5, 2, 3);
        let mut rng = crate::sd::ops::Rng::new(3);
        let x = rng.normals(lh * lw * folder.cfg.in_channels);
        let raw_text = rng.normals(n_txt * folder.cfg.joint_dim);
        let text = folder.embed_text(&raw_text)?;
        let rope = folder.rope(n_txt, &[(0, lh, lw)]);
        let want = folder.forward(&x, lh * lw, &text, n_txt, 700.0, None, &rope);
        assert!(want.iter().all(|v| v.is_finite()) && want.iter().any(|&v| v != 0.0));
        for f in [&bfl, &plain] {
            let tr = Flux2Transformer::load(f, Quant::Bf16)?;
            assert_eq!(tr.cfg, folder.cfg, "{}", f.display());
            let text = tr.embed_text(&raw_text)?;
            let got = tr.forward(&x, lh * lw, &text, n_txt, 700.0, None, &rope);
            assert_eq!(got, want, "{}", f.display());
        }
        // A guidance embedder is found and read: the scale changes the velocity.
        let tr = Flux2Transformer::load(&guided, Quant::Bf16)?;
        assert!(tr.cfg.guidance_embeds);
        let a = tr.forward(&x, lh * lw, &text, n_txt, 700.0, Some(2.0), &rope);
        let b = tr.forward(&x, lh * lw, &text, n_txt, 700.0, Some(4.0), &rope);
        assert!(a != b && a.iter().all(|v| v.is_finite()));
        // The quantized block weights run, close to the stored ones'.
        let q8 = Flux2Transformer::load(&bfl, Quant::Q8)?;
        let got = q8.forward(&x, lh * lw, &text, n_txt, 700.0, None, &rope);
        let (dot, na, nb) = got.iter().zip(&want).fold((0f64, 0f64, 0f64), |(d, a, b), (&x, &y)| {
            (d + (x * y) as f64, a + (x * x) as f64, b + (y * y) as f64)
        });
        assert!(dot / (na * nb).sqrt() > 0.99, "q8 cosine {}", dot / (na * nb).sqrt());

        // The pipeline with the file as its transformer, and with the file as the model.
        let mut prm = None;
        let mut images = Vec::new();
        for (model, o) in [
            (dir.to_str().unwrap(), options()),
            (
                dir.to_str().unwrap(),
                Options {
                    transformer: Some(bfl.to_string_lossy().into_owned()),
                    ..options()
                },
            ),
            (
                bfl.to_str().unwrap(),
                Options {
                    base: Some(dir.to_string_lossy().into_owned()),
                    ..options()
                },
            ),
        ] {
            let mut p = Pipeline::load(model, o)?;
            let prm = prm.get_or_insert_with(|| {
                let mut prm = p.params("a cat");
                prm.steps = 2;
                (prm.width, prm.height) = (32, 32);
                prm
            });
            images.push(p.generate(prm, &mut |_, _| true)?.0.rgb);
        }
        assert!(images[0] == images[1] && images[0] == images[2]);
        Ok(())
    })();
    std::fs::remove_dir_all(&dir).ok();
    res.unwrap();
}

/// `OXINFER_TINY_FLUX2_OUT=DIR cargo test --release --lib flux2 -- --ignored` writes the folder
/// to `DIR/flux2-klein-tiny` and leaves it there (to point a server at).
#[test]
#[ignore]
fn write_tiny_flux2_out() {
    let Some(out) = std::env::var_os("OXINFER_TINY_FLUX2_OUT") else {
        eprintln!("set OXINFER_TINY_FLUX2_OUT=DIR to write DIR/flux2-klein-tiny");
        return;
    };
    let dir = Path::new(&out).join("flux2-klein-tiny");
    tiny::write_tiny_release(&dir, true).unwrap();
    eprintln!("wrote {}", dir.display());
}
