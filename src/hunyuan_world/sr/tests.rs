use super::*;

#[test]
fn quarter_wrap_then_reflect() {
    let image = RgbImage {
        width: 7,
        height: 3,
        data: (0..21)
            .flat_map(|i| {
                let v = i / 7 * 10 + i % 7;
                [v, v + 40, v + 80]
            })
            .collect(),
    };
    let (f, h, w) = pack(&image).unwrap();
    assert_eq!((h, w), (2, 5));
    let byte = |i: usize| f.as_chunks::<12>().0[i].map(|v| (v * 255.).round() as u8);
    assert_eq!(byte(0), [6, 0, 16, 10, 46, 40, 56, 50, 86, 80, 96, 90]);
    assert_eq!(byte(9), [20, 26, 10, 16, 60, 66, 50, 56, 100, 106, 90, 96]);
}

#[test]
fn dense_growth_and_leaky_activation() -> Result<()> {
    crate::gpu::on_cpu(|| {
        // Follow the first channel through all four concatenations. The
        // first layer negates it, each activation scales it by one fifth.
        let conv = |i: usize| {
            let cin = FEATURES + i * GROWTH;
            let cout = if i == 4 { FEATURES } else { GROWTH };
            let mut weights = vec![0.; cin * cout];
            if i == 0 {
                weights[0] = -1.;
            } else {
                weights[cin - GROWTH] = 1.;
            }
            Conv::from_kernel(&weights, cout, cin, 1, None)
        };
        let dense = Dense([conv(0)?, conv(1)?, conv(2)?, conv(3)?, conv(4)?]);
        let mut x = vec![1.; FEATURES * 5];
        dense.apply(&mut x, 1, 5, &mut Scratch::new(5));
        for p in x.as_chunks::<FEATURES>().0 {
            assert!((p[0] - (1. - 0.2f32.powi(5))).abs() < 1e-6);
            assert!(p[1..].iter().all(|&v| v == 1.));
        }
        Ok(())
    })
}

#[test]
fn reconstruction_tiles_and_trunk_strips_have_all_neighbors() -> Result<()> {
    crate::gpu::on_cpu(|| {
        // Deliberately shift every feature at each convolution so that a
        // missing row or column of context is visible at the boundary.
        let shift = |cout: usize| {
            let mut w = vec![0.; cout * FEATURES * 9];
            for i in 0..cout {
                w[(i * FEATURES + i) * 9 + if i == 0 { 0 } else { 8 }] = 1.;
            }
            Conv::from_kernel(&w, cout, FEATURES, 3, None)
        };
        let dense = || -> Result<Dense> {
            // Connect each growth layer only to the previous one and
            // shift one row down, exercising the full 15 rows of context.
            let layer = |i: usize| {
                let cin = FEATURES + i * GROWTH;
                let cout = if i == 4 { FEATURES } else { GROWTH };
                let mut weights = vec![0.; cin * cout * 9];
                let col = if i == 0 { 0 } else { cin - GROWTH };
                weights[col * 9 + 7] = 1.;
                Conv::from_kernel(&weights, cout, cin, 3, None)
            };
            Ok(Dense([layer(0)?, layer(1)?, layer(2)?, layer(3)?, layer(4)?]))
        };
        let model = Upsampler {
            first: shift(FEATURES)?,
            blocks: vec![[dense()?, dense()?, dense()?]],
            body: shift(FEATURES)?,
            up: [shift(FEATURES)?, shift(FEATURES)?],
            hr: shift(FEATURES)?,
            last: shift(3)?,
        };
        let vertical = vec![1.; 37 * FEATURES];
        let full = model.trunk(&vertical, 1, 37);
        let strips = model.trunk(&vertical, 1, 17);
        assert_eq!(full, strips);
        assert!(strips[0] > strips[36 * FEATURES]);
        let x: Vec<_> = (0..4 * 8 * FEATURES).map(|i| (i % 29) as f32 / 29.).collect();
        let full = model.reconstruct(&x, 8, 14, 22, 512);
        let tiled = model.reconstruct(&x, 8, 14, 22, 9);
        assert_eq!(full.data, tiled.data);
        assert!(full.data.iter().any(|&v| v != 0));
        Ok(())
    })
}

#[test]
fn rejects_the_4x_input_projection() -> Result<()> {
    let f = crate::testdir::path("real-esrgan-x4-tiny.safetensors");
    let mut t = crate::flux::tiny::Tensors::new(67);
    t.add("params_ema.conv_first.weight", &[64, 3, 3, 3], 1., 0.);
    t.write(&f)?;
    let path = resolve(f.to_str().unwrap(), None)?;
    let error = Upsampler::load(&path).err().unwrap().to_string();
    assert!(error.contains("conv_first") && error.contains("[64, 12, 3, 3]"), "{error}");
    Ok(())
}

#[cfg(feature = "hf")]
#[test]
fn missing_or_corrupt_auto_checkpoint() -> Result<()> {
    let dir = crate::testdir::TestDir::new("real-esrgan-cache");
    let cache = Some(dir.path());
    crate::hf::cache_only(|| {
        let err = resolve("auto", cache).unwrap_err().to_string();
        assert!(err.contains(crate::hf::CACHE_ONLY_WHY) || err.contains("offline"), "{err}");
        let model = dir.join("xinntao--Real-ESRGAN");
        std::fs::create_dir_all(&model)?;
        std::fs::write(model.join("RealESRGAN_x2plus.pth"), b"wrong data")?;
        assert!(resolve("auto", cache).unwrap_err().to_string().contains("SHA-256"));
        Ok(())
    })
}

/// Reference RGB8 from the official x2plus weights with the FP32 BasicSR
/// RRDBNet and the same horizontal wrap, reflected odd edges and crop.
#[test]
#[ignore = "set OXINFER_REALESRGAN_X2PLUS to RealESRGAN_x2plus.pth"]
fn released_2xplus() -> Result<()> {
    let path = std::env::var("OXINFER_REALESRGAN_X2PLUS")?;
    let model = Upsampler::load(Path::new(&path))?;
    let (w, h) = (95, 47);
    let data = (0..w * h)
        .flat_map(|p| {
            let (x, y) = (p % w, p / w);
            [
                (x * 255 / (w - 1)) as u8,
                (y * 255 / (h - 1)) as u8,
                ((x * 31 + y * 53) % 128 + 64) as u8,
            ]
        })
        .collect();
    let img = model.upscale(&RgbImage { width: w, height: h, data })?;
    assert_eq!((img.width, img.height), (190, 94));
    for (x, y, expected) in [
        (0, 0, [28, 0, 65]),
        (189, 93, [216, 254, 100]),
        (0, 47, [37, 121, 144]),
        (189, 47, [190, 144, 112]),
        (95, 47, [134, 133, 133]),
        (94, 15, [126, 47, 126]),
    ] {
        let p = (y * img.width + x) * 3;
        for (actual, want) in img.data[p..p + 3].iter().zip(expected) {
            assert!(actual.abs_diff(want) <= 1, "{x},{y}: {actual} vs {want}");
        }
    }
    Ok(())
}
