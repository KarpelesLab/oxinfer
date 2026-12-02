//! Tests on the tiny random bundle ([`super::tiny`]) and on the pipeline's arithmetic.

use super::*;

fn tmp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("oxinfer-kandinsky-sr-{tag}-{}", std::process::id()))
}

fn options() -> Options {
    Options {
        // Not Auto: the test process must not settle on a GPU other tests do not use.
        device: crate::platform::DevicePref::Cpu,
        ..Options::default()
    }
}

/// The input of the checks (`tools/kandinsky_sr_tiny.py` builds the same one).
fn input(w: usize, h: usize) -> RgbImage {
    let data = (0..w * h * 3).map(|i| ((i * 7 + i / (3 * w) * 13) % 251) as u8).collect();
    RgbImage { width: w, height: h, data }
}

fn tiny(tag: &str, baked: bool) -> (PathBuf, Pipeline) {
    let dir = tmp(tag);
    tiny::write_tiny_release(&dir, baked).unwrap();
    let pipe = Pipeline::load(&dir.to_string_lossy(), options()).unwrap();
    (dir, pipe)
}

fn run(pipe: &mut Pipeline, img: &RgbImage, set: &[(&str, &str)]) -> (Image, Timings) {
    let mut p = pipe.params();
    for (k, v) in set {
        p.set(k, v).unwrap();
    }
    pipe.upscale(img, &p, &mut |_, _| true).unwrap()
}

/// The reference's `tile_positions` (kandinsky_image_sr/tiling.py) at the sizes its tests and
/// the pipeline's defaults give.
#[test]
fn tiles_as_the_reference_places_them() {
    assert_eq!(tile_positions(256, 256, 192), [0]);
    assert_eq!(tile_positions(100, 256, 192), [0]);
    assert_eq!(tile_positions(300, 256, 192), [0, 44]);
    assert_eq!(tile_positions(448, 256, 192), [0, 192]);
    assert_eq!(tile_positions(1024, 256, 192), [0, 192, 384, 576, 768]);
    assert_eq!(tile_positions(2048, 1024, 768), [0, 768, 1024]);
    assert_eq!(tile_positions(640, 256, 192), [0, 192, 384]);
    // No overlap: a stride of the tile.
    assert_eq!(tile_positions(512, 256, 256), [0, 256]);
}

#[test]
fn windows_keep_the_image_border() {
    let w = window(8, false, false);
    assert_eq!(w[0], 0.0);
    assert!((w[2] - 0.5).abs() < 1e-6 && (w[4] - 1.0).abs() < 1e-6 && (w[6] - 0.5).abs() < 1e-6);
    let first = window(8, true, false);
    assert_eq!(first[..4], [1.0; 4]);
    assert_eq!(first[4..], w[4..]);
    let last = window(8, false, true);
    assert_eq!(last[4..], [1.0; 4]);
    assert_eq!(window(8, true, true), [1.0; 8]);
}

#[test]
fn settings_by_name() {
    let mut p = Params {
        scale: 4,
        creativity: None,
        one_step_t: None,
        overlap: None,
    };
    p.set("scale", "x2").unwrap();
    p.set("creativity", "6").unwrap();
    p.set("overlap", "0.5").unwrap();
    assert_eq!((p.scale, p.creativity, p.overlap), (2, Some(6), Some(0.5)));
    p.set("creativity", "").unwrap();
    p.set("one_step_t", "0.134").unwrap();
    assert_eq!((p.creativity, p.one_step_t), (None, Some(0.134)));
    assert!(p.set("scale", "big").is_err());
    assert!(p.set("steps", "4").is_err());
    let mut o = Options::default();
    o.set("quant", "q8").unwrap();
    o.set("device", "cpu").unwrap();
    assert_eq!(o.quant, Quant::Q8);
    assert!(o.set("text_quant", "q8").is_err());
}

/// The reference's `_resolve_timestep` on the released bundle's `model_index.json` values.
#[test]
fn timesteps_of_scales_and_creativity_levels() {
    let (dir, pipe) = tiny("timesteps", true);
    let t = |set: &[(&str, &str)]| {
        let mut p = pipe.params();
        for (k, v) in set {
            p.set(k, v).unwrap();
        }
        pipe.timestep(&p)
    };
    assert_eq!(pipe.params().scale, 4);
    assert_eq!(t(&[]).unwrap(), 0.244);
    assert_eq!(t(&[("scale", "2")]).unwrap(), 0.15);
    assert_eq!(t(&[("scale", "1")]).unwrap(), 0.05);
    for (scale, level, want) in [
        ("4", "0", 0.17),
        ("4", "4", 0.244),
        ("4", "8", 0.38),
        ("2", "0", 0.07),
        ("2", "7", 0.27),
    ] {
        assert_eq!(t(&[("scale", scale), ("creativity", level)]).unwrap(), want);
    }
    for (level, want) in [("0", 0.005), ("1", 0.015), ("3", 0.035), ("4", 0.05), ("8", 0.118)] {
        assert_eq!(t(&[("scale", "1"), ("creativity", level)]).unwrap(), want);
    }
    assert_eq!(t(&[("one_step_t", "0.312")]).unwrap(), 0.312);
    // Not a row of the tables, out of range, both given, a scale the bundle does not list.
    assert!(t(&[("one_step_t", "0.2")]).is_err());
    assert!(t(&[("one_step_t", "1.5")]).is_err());
    assert!(t(&[("creativity", "9")]).is_err());
    assert!(t(&[("creativity", "4"), ("one_step_t", "0.244")]).is_err());
    assert!(t(&[("scale", "3")]).is_err());
    // A bundle whose x1 default is 0.025 keeps the earlier x1 table (0.01 and 0.02 in it).
    let mut pipe = pipe;
    for d in &mut pipe.default_t {
        if d.0 == 1 {
            d.1 = 0.025;
        }
    }
    for (level, want) in [(0, 0.005), (1, 0.01), (3, 0.02), (4, 0.025), (8, 0.10)] {
        let mut p = pipe.params();
        (p.scale, p.creativity) = (1, Some(level));
        assert_eq!(pipe.timestep(&p).unwrap(), want);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn folders_are_recognised() {
    let (dir, _) = tiny("detect", true);
    assert!(is_kandinsky_sr(&dir));
    assert!(!is_kandinsky_sr(&dir.join("vae")));
    // Without model_index.json: the transformer's class.
    std::fs::remove_file(dir.join("model_index.json")).unwrap();
    assert!(is_kandinsky_sr(&dir));
    std::fs::remove_dir_all(&dir).ok();
    let other = tmp("detect-other");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("model_index.json"), r#"{"_class_name": "Flux2KleinPipeline"}"#).unwrap();
    assert!(!is_kandinsky_sr(&other));
    std::fs::remove_dir_all(&other).ok();
}

/// Sizes of the three scales: a single padded tile, several tiles, sides that are not
/// multiples of anything; and the progress callback sees every tile.
#[test]
fn sizes_tiles_and_progress() {
    let (dir, mut pipe) = tiny("sizes", true);
    assert_eq!((pipe.tile, pipe.overlap, pipe.scales.clone()), (64, 0.25, vec![1, 2, 4]));
    for (w, h, scale, tiles) in [
        // x4: 16-pixel tiles at a stride of 12.
        (16usize, 16usize, "4", 1usize),
        (10, 7, "4", 1),
        (30, 16, "4", 3),
        // x2: 32-pixel tiles at a stride of 24.
        (40, 33, "2", 4),
        // x1: 64-pixel tiles at a stride of 48.
        (70, 50, "1", 2),
    ] {
        let img = input(w, h);
        let mut seen = Vec::new();
        let mut p = pipe.params();
        p.set("scale", scale).unwrap();
        let (out, tm) = pipe
            .upscale(&img, &p, &mut |i, n| {
                seen.push((i, n));
                true
            })
            .unwrap();
        let s: usize = scale.parse().unwrap();
        assert_eq!(
            (out.width, out.height, out.rgb.len()),
            (w * s, h * s, w * s * h * s * 3),
            "{w}x{h} x{s}"
        );
        assert_eq!((tm.tiles, tm.tokens), (tiles, 16), "{w}x{h} x{s}");
        assert_eq!(seen, (1..=tiles).map(|i| (i, tiles)).collect::<Vec<_>>());
        assert!(out.rgb.iter().any(|&v| v != out.rgb[0]));
    }
    // The same call twice: the same bytes (no noise, no seed).
    let img = input(30, 16);
    assert_eq!(run(&mut pipe, &img, &[]).0.rgb, run(&mut pipe, &img, &[]).0.rgb);
    // Another timestep: another image.
    assert_ne!(run(&mut pipe, &img, &[]).0.rgb, run(&mut pipe, &img, &[("creativity", "8")]).0.rgb);
    // A progress callback returning false stops the call; so does the cancel flag.
    let p = pipe.params();
    assert!(pipe.upscale(&img, &p, &mut |_, _| false).is_err());
    assert!(
        pipe.upscale(
            &RgbImage {
                width: 4,
                height: 4,
                data: vec![0; 5]
            },
            &p,
            &mut |_, _| true
        )
        .is_err()
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A bundle whose blocks keep their modulation layer, and quantized block matrices, load and
/// run.
#[test]
fn modulation_layer_and_quantized_weights() {
    let (dir, mut pipe) = tiny("layer", false);
    assert!(!pipe.transformer().cfg.baked_modulation);
    let img = input(20, 16);
    let (a, _) = run(&mut pipe, &img, &[]);
    assert_eq!((a.width, a.height), (80, 64));
    std::fs::remove_dir_all(&dir).ok();
    let dir = tmp("q8");
    tiny::write_tiny_release(&dir, true).unwrap();
    let bf16 = Pipeline::load(&dir.to_string_lossy(), options()).unwrap();
    let mut o = options();
    o.quant = Quant::Q8;
    let q8 = Pipeline::load(&dir.to_string_lossy(), o).unwrap();
    let (l, c) = (tiny::LATENT_TILE, 4);
    let z: Vec<f32> = (0..l * l * c).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
    let rope = bf16.transformer().rope(l / 2, l / 2, [1.0; 3]);
    let a = bf16.transformer().forward(&z, l, l, 12, &rope);
    let b = q8.transformer().forward(&z, l, l, 12, &rope);
    let (num, den) = a.iter().zip(&b).fold((0f64, 0f64), |(n, d), (&x, &y)| {
        (n + ((x - y) as f64).powi(2), d + (x as f64).powi(2))
    });
    let rel = (num / den).sqrt();
    assert!(rel > 0.0 && rel < 0.1, "q8 against bf16: {rel}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A wrong component is refused with what is wrong.
#[test]
fn mismatched_bundles_are_refused() {
    let dir = tmp("refused");
    tiny::write_tiny_release(&dir, true).unwrap();
    let edit = |file: &str, f: &dyn Fn(&mut serde_json::Value)| {
        let p = dir.join(file);
        let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        f(&mut v);
        std::fs::write(&p, v.to_string()).unwrap();
    };
    let err = |dir: &Path| format!("{:#}", Pipeline::load(&dir.to_string_lossy(), options()).err().unwrap());
    edit("model_index.json", &|v| v["tile_size"] = 128.into());
    assert!(err(&dir).contains("tile_size 128"), "{}", err(&dir));
    edit("model_index.json", &|v| v["tile_size"] = 64.into());
    edit("transformer/config.json", &|v| v["num_visual_blocks"] = 3.into());
    assert!(err(&dir).contains("visual_transformer_blocks.2"), "{}", err(&dir));
    std::fs::remove_dir_all(&dir).ok();
}

/// Every 97th byte of the reference pipeline's output on the tiny bundle, from
/// `tools/kandinsky_sr_tiny.py` (the release's `KandinskyImageSRPipeline` in float32, PyTorch
/// 2.15 on the CPU): a 30 x 16 input at x4 (three tiles blended), at x2 with creativity 6 and
/// at x1 (one padded tile each), without the model's rounding of q and k to bf16.
#[rustfmt::skip]
const X4_NO_ROUND: [u8; 238] = [131, 109, 142, 113, 145, 156, 163, 113, 133, 113, 115, 132, 160, 147, 114, 123, 160, 125, 184, 103, 122, 141, 125, 119, 160, 87, 128, 136, 123, 172, 194, 140, 93, 108, 100, 127, 94, 147, 89, 128, 102, 172, 117, 123, 150, 123, 143, 94, 135, 157, 144, 107, 171, 106, 97, 159, 175, 163, 166, 90, 161, 87, 131, 160, 109, 129, 121, 153, 91, 121, 83, 167, 183, 174, 143, 151, 159, 209, 90, 118, 142, 171, 113, 80, 114, 138, 135, 140, 158, 123, 94, 122, 89, 149, 64, 120, 121, 210, 23, 97, 127, 36, 146, 125, 115, 80, 132, 52, 123, 159, 144, 144, 136, 86, 116, 151, 129, 132, 111, 132, 99, 208, 100, 92, 160, 116, 171, 175, 134, 127, 88, 172, 123, 158, 167, 151, 157, 115, 72, 142, 101, 116, 162, 131, 94, 112, 139, 130, 105, 76, 103, 111, 156, 170, 137, 98, 159, 110, 47, 62, 79, 38, 94, 153, 96, 144, 114, 137, 92, 152, 118, 197, 92, 144, 105, 180, 83, 114, 156, 180, 178, 95, 115, 131, 104, 156, 122, 141, 106, 103, 151, 68, 92, 152, 142, 156, 125, 107, 117, 89, 110, 170, 129, 147, 145, 116, 98, 142, 144, 159, 136, 107, 94, 102, 145, 147, 125, 124, 92, 122, 160, 86, 150, 207, 156, 135, 156, 117, 148, 167, 149, 135, 133, 122, 125, 116, 118, 122];
#[rustfmt::skip]
const X2_C6_NO_ROUND: [u8; 60] = [138, 138, 154, 142, 106, 89, 60, 88, 159, 105, 145, 158, 127, 143, 93, 142, 146, 109, 161, 151, 127, 181, 136, 150, 134, 123, 143, 115, 117, 96, 99, 69, 121, 68, 115, 110, 75, 124, 108, 142, 144, 157, 117, 172, 64, 139, 105, 91, 80, 130, 105, 80, 180, 127, 200, 102, 148, 128, 130, 50];
const X1_NO_ROUND: [u8; 15] = [140, 140, 159, 135, 169, 144, 200, 118, 167, 124, 110, 69, 127, 146, 103];
/// The x2 case with the rounding, as the model runs.
#[rustfmt::skip]
const X2_C6: [u8; 60] = [138, 138, 154, 142, 106, 89, 60, 88, 159, 105, 145, 158, 127, 143, 93, 142, 146, 109, 161, 151, 127, 181, 136, 150, 134, 123, 143, 115, 117, 96, 99, 69, 121, 68, 115, 110, 75, 124, 108, 142, 144, 157, 117, 172, 64, 139, 105, 90, 80, 130, 105, 80, 180, 127, 200, 102, 149, 128, 130, 50];

/// The pipeline on the tiny bundle against the reference's on the same files: tiles, the
/// bicubic upscale, both halves of the VAE, the transformer, the correction and the blending.
/// The outputs are 8-bit and truncated, so a value at a byte's edge can land on either side:
/// a difference of 1 is allowed without the rounding of q and k, 2 with it (a q or k value
/// on a bf16 rounding boundary moves by 0.4%).
#[test]
fn tiny_bundle_as_the_reference_runs_it() {
    let (dir, mut pipe) = tiny("reference", true);
    let img = input(30, 16);
    let check = |out: &Image, want: &[u8], size: (usize, usize), tol: u8, what: &str| {
        assert_eq!((out.width, out.height), size, "{what}");
        let got: Vec<u8> = out.rgb.iter().step_by(97).copied().collect();
        assert_eq!(got.len(), want.len(), "{what}");
        let worst = got.iter().zip(want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        let off = got.iter().zip(want).filter(|(a, b)| a != b).count();
        assert!(
            worst <= tol,
            "{what}: bytes differ by up to {worst} ({off} of {})\n{got:?}",
            want.len()
        );
        // Mostly the same bytes, not merely close ones.
        assert!(off * 5 <= want.len(), "{what}: {off} of {} bytes differ", want.len());
    };
    check(
        &run(&mut pipe, &img, &[("scale", "2"), ("creativity", "6")]).0,
        &X2_C6,
        (60, 32),
        2,
        "x2, as the model runs",
    );
    pipe.tr.qk_round = false;
    check(&run(&mut pipe, &img, &[]).0, &X4_NO_ROUND, (120, 64), 1, "x4");
    check(
        &run(&mut pipe, &img, &[("scale", "2"), ("creativity", "6")]).0,
        &X2_C6_NO_ROUND,
        (60, 32),
        1,
        "x2",
    );
    check(&run(&mut pipe, &img, &[("scale", "1")]).0, &X1_NO_ROUND, (30, 16), 1, "x1");
    std::fs::remove_dir_all(&dir).ok();
}

/// Writes the tiny bundle to `$OXINFER_KANDINSKY_SR_TINY` for `tools/kandinsky_sr_tiny.py`.
#[test]
#[ignore = "a tool: writes the tiny bundle for tools/kandinsky_sr_tiny.py"]
fn write_tiny_bundle() {
    let dir = std::env::var_os("OXINFER_KANDINSKY_SR_TINY").expect("OXINFER_KANDINSKY_SR_TINY=DIR");
    tiny::write_tiny_release(Path::new(&dir), true).unwrap();
}
