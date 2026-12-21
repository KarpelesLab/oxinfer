//! Tiny hand-made OCRia models (ONNX graphs built in code) for the tests of the pipeline, the OCR
//! endpoint and the loaders without the released ones ([`write`]).

use crate::onnx::build::{A, model, node, tensor};
use std::path::Path;

/// Writes into the folder `dir` tiny hand-made models in OCRia's interfaces: a detector whose probability is high
/// on dark pixels (a 2 x 2 stride-2 conv of minus the mean, a sigmoid), a router that always says
/// Latin and upright, a Latin recognizer whose 32 x 4 stride-4 conv reads "x" on dark columns and
/// the blank on light ones (charset `["x", "y"]`).
pub fn write(dir: &Path) {
    let k = 12.0f32;
    let det = model(
        &[
            node(
                "Conv",
                &["x", "dw", "db"],
                &["c"],
                &[("strides", A::Is(&[2, 2])), ("kernel_shape", A::Is(&[2, 2]))],
            ),
            node("Sigmoid", &["c"], &["prob"], &[]),
        ],
        &[
            tensor("dw", &[1, 3, 2, 2], 1, &[-k / 12.0; 12], &[]),
            tensor("db", &[1], 1, &[-2.0], &[]),
        ],
        &["x"],
        &["prob"],
    );
    std::fs::write(dir.join("det.onnx"), det).unwrap();
    std::fs::write(dir.join("det.meta.json"), r#"{"thresh": 0.55}"#).unwrap();
    let router = model(
        &[
            node("ReduceMean", &["x"], &["m"], &[("axes", A::Is(&[1, 2, 3])), ("keepdims", A::I(0))]),
            node("Unsqueeze", &["m", "ax"], &["m2"], &[]),
            node("Gemm", &["m2", "gw", "gb"], &["group"], &[("transB", A::I(1))]),
            node("Gemm", &["m2", "fw", "fb"], &["flip"], &[("transB", A::I(1))]),
        ],
        &[
            tensor("ax", &[1], 7, &[], &[1]),
            tensor("gw", &[4, 1], 1, &[0.0; 4], &[]),
            tensor("gb", &[4], 1, &[6.0, 0.0, 0.0, 0.0], &[]),
            tensor("fw", &[2, 1], 1, &[0.0; 2], &[]),
            tensor("fb", &[2], 1, &[6.0, 0.0], &[]),
        ],
        &["x"],
        &["group", "flip"],
    );
    std::fs::write(dir.join("router.onnx"), router).unwrap();
    // Logits from the middle rows' mean m: blank = 8 m, "x" = -8 m, "y" = -10.
    let mid: Vec<f32> = (0..32 * 4)
        .map(|i| if (13..19).contains(&(i / 4)) { 8.0 / 24.0 } else { 0.0 })
        .collect();
    let mut w = mid.clone();
    w.extend(mid.iter().map(|v| -v));
    w.extend(vec![0.0; 32 * 4]);
    let rec = model(
        &[
            node(
                "Conv",
                &["x", "rw", "rb"],
                &["c"],
                &[("strides", A::Is(&[32, 4])), ("kernel_shape", A::Is(&[32, 4]))],
            ),
            node("Squeeze", &["c", "sq"], &["h"], &[]),
            node("ReduceMax", &["h"], &["mx"], &[("axes", A::Is(&[1])), ("keepdims", A::I(0))]),
            node("ArgMax", &["h"], &["ids"], &[("axis", A::I(1)), ("keepdims", A::I(0))]),
            node("ReduceLogSumExp", &["h"], &["lse"], &[("axes", A::Is(&[1])), ("keepdims", A::I(0))]),
            node("Sub", &["mx", "lse"], &["d"], &[]),
            node("Exp", &["d"], &["conf"], &[]),
        ],
        &[
            tensor("rw", &[3, 1, 32, 4], 1, &w, &[]),
            tensor("rb", &[3], 1, &[0.0, 0.0, -10.0], &[]),
            tensor("sq", &[1], 7, &[], &[2]),
        ],
        &["x"],
        &["ids", "conf"],
    );
    std::fs::write(dir.join("rec_latin.onnx"), rec).unwrap();
    std::fs::write(dir.join("rec_latin.charset.json"), r#"["x", "y"]"#).unwrap();
}
