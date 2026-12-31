use super::*;
use crate::safetensors::ModelFiles;

fn fixture() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sam3_tiny")
}

#[test]
fn input_checks() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Sam3>();
    let mut opt = Sam3Options::default();
    assert!(check_input(&[], 0, 1, &opt).is_err());
    assert!(check_input(&[0; 3], usize::MAX, 1, &opt).is_err());
    assert!(check_input(&[0; 3], 1, 2, &opt).is_err());
    assert!(check_input(&[0; 6], 1, 2, &opt).is_ok());
    opt.threshold = f32::NAN;
    assert!(check_input(&[0; 3], 1, 1, &opt).is_err());
    opt.threshold = 0.0;
    opt.mask_threshold = 1.1;
    assert!(check_input(&[0; 3], 1, 1, &opt).is_err());
}

/// Reproduce with tools/sam3_reference.py. The generated fixture uses
/// deterministic random weights, a rectangular input, and a tiny CLIP BPE.
#[test]
fn transformers_reference() -> Result<()> {
    compare_reference(&fixture(), false)
}

/// Optional full architecture check. Run tools/sam3_reference.py --full DIR first.
#[test]
#[ignore = "set OXINFER_SAM3_REFERENCE to the full synthetic checkpoint"]
fn full_size_reference() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("OXINFER_SAM3_REFERENCE").context("set OXINFER_SAM3_REFERENCE")?);
    compare_reference(&dir, true)
}

fn compare_reference(dir: &Path, full: bool) -> Result<()> {
    let reference = ModelFiles::open_file(&dir.join("reference.safetensors"), false)?;
    let check = |key, x: &[f32], tolerance| -> Result<()> {
        let expected = reference.f32(key)?;
        assert_eq!(x.len(), expected.len(), "{key} length");
        // Accumulated rounding in the full 32-layer image tower scales
        // with the activations. Keep the tiny fixture's absolute limits.
        let scale = if full {
            expected.iter().map(|v| v.abs()).fold(1.0, f32::max)
        } else {
            1.0
        };
        let error = x.iter().zip(expected).map(|(a, b)| (a - b).abs()).max_by(f32::total_cmp).unwrap();
        eprintln!("{key}: max abs {error:.4e}, scale {scale:.4e}");
        ensure!(error <= tolerance * scale, "{key} error {error} exceeds tolerance");
        Ok(())
    };
    assert!(is_model(dir));
    let rgb = std::fs::read(dir.join("input.rgb"))?;
    let (width, height) = (47, 25);
    let prompt = "Red cat";
    let model = Sam3::load(dir)?;
    assert!(model.text.ids("  ").is_err());
    assert!(model.text.ids(&"red ".repeat(31)).is_err());
    let mut tick = || Ok(());
    let ids = model.text.ids(prompt)?;
    check("ids", &ids.iter().map(|&v| v as f32).collect::<Vec<_>>(), 0.0)?;
    let text = model.text.forward(&ids, &mut tick)?;
    check("text", &text, 1e-5)?;
    let pixels = model.vision.pixels(&rgb, width, height);
    check("pixels", &pixels, 1e-6)?;
    let backbone = model.vision.backbone(&pixels, &mut tick)?;
    check("backbone", &backbone, 1e-5)?;
    let coarse = model.vision.level(&backbone, 0);
    check("coarse", &coarse, 1e-5)?;
    let pred = model.detector.forward(coarse, &text, &mut tick)?;
    check("image", &pred.image, 1e-5)?;
    check("queries", &pred.queries, 1e-5)?;
    check("presence", &[pred.presence], 1e-5)?;
    check("boxes", pred.boxes.as_flattened(), 1e-5)?;
    check("logits", &pred.logits, 1e-5)?;
    let all = (0..pred.boxes.len()).map(|i| (i, 0.0)).collect::<Vec<_>>();
    let masks = model.masks.forward(&model.vision, &backbone, &text, &pred, &all, &mut tick)?;
    check("masks", &masks, 1e-4)?;

    // Also exercise the public interface, including early cancellation.
    let opt = Sam3Options {
        threshold: 0.0,
        max_masks: 4,
        ..Default::default()
    };
    let no_masks = Sam3Options { max_masks: 0, ..opt };
    assert!(model.segment(&rgb, width, height, prompt, &no_masks)?.is_empty());
    assert!(model.segment(&rgb, width, height, prompt, &Sam3Options::default())?.is_empty());
    let cancel = model.segment_with(&rgb, width, height, prompt, &opt, |done, _| {
        ensure!(done < 3, "cancelled");
        Ok(())
    });
    assert_eq!(cancel.unwrap_err().to_string(), "cancelled");
    let mut steps = Vec::new();
    let start = crate::clock::Instant::now();
    let out = model.segment_with(&rgb, width, height, prompt, &opt, |done, total| {
        steps.push((done, total));
        Ok(())
    })?;
    eprintln!("segment: {:.2} ms", start.elapsed().as_secs_f64() * 1000.0);
    assert_eq!(steps, (0..steps.len()).map(|i| (i, steps.len() - 1)).collect::<Vec<_>>());
    let scores = reference.f32("logits")?;
    let presence = ops::sigmoid(reference.f32("presence")?[0]);
    let boxes = reference.f32("boxes")?;
    let masks = reference.f32("probabilities")?;
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    assert_eq!(out.len(), opt.max_masks);
    for (instance, i) in out.iter().zip(order) {
        let score = ops::sigmoid(scores[i]) * presence;
        assert!((instance.score - score).abs() < 1e-5);
        for (j, v) in instance.bbox.iter().enumerate() {
            let scale = if j % 2 == 0 { width } else { height };
            assert!((v - boxes[i * 4 + j] * scale as f32).abs() < 1e-4);
        }
        let n = width * height;
        assert_eq!(instance.mask.len(), n);
        for (&value, &p) in instance.mask.iter().zip(&masks[i * n..][..n]) {
            assert_eq!(value, if p > opt.mask_threshold { 255 } else { 0 });
        }
    }
    Ok(())
}

#[test]
fn video_detector_with_legacy_clip_tables() -> Result<()> {
    use crate::testdir::TestDir;
    use serde_json::json;
    use std::fs;

    let src = fixture();
    let tmp = TestDir::new("sam3-detector");
    let dir = tmp.path();
    let weights = ModelFiles::open(&src, false)?;
    let tensors = weights
        .names()
        .map(|k| -> Result<_> {
            Ok((
                format!("detector_model.{k}"),
                weights.info(k).unwrap().shape.clone(),
                weights.f32(k)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    crate::cellgemma::tiny::write_safetensors(&dir.join("model.safetensors"), &tensors)?;
    for name in ["vocab.json", "merges.txt", "tokenizer_config.json"] {
        fs::copy(src.join(name), dir.join(name))?;
    }
    let mut cfg = json!({"model_type":"sam3_video","detector_config":config(&src)?});
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    assert!(is_model(dir));
    let model = Sam3::load(dir)?;
    assert_eq!(model.text.ids("Red cat")?, [78, 77, 2, 0, 57, 79]);
    let opts = Sam3Options {
        threshold: 0.25,
        ..Default::default()
    };
    let out = model.segment(&fs::read(src.join("input.rgb"))?, 47, 25, "Red cat", &opts)?;
    assert_eq!(out.len(), 2);
    assert!((out[0].score - 0.2845867).abs() < 1e-5);
    assert_eq!(out[0].mask.iter().filter(|&&m| m == 255).count(), 1042);

    cfg["detector_config"]["detr_decoder_config"]["num_queries"] = json!(10);
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    assert!(Sam3::load(dir).unwrap_err().to_string().contains("query_embed"));
    fs::write(dir.join("config.json"), r#"{"model_type":"sam3_tracker_video"}"#)?;
    assert!(!is_model(dir));
    Ok(())
}
