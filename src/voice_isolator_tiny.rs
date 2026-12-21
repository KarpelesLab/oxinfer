//! A tiny random voice isolator (uniform noise from a fixed-seed generator: deterministic,
//! meaningless) for the tests of the model, the isolation endpoint and the loaders without the
//! real one ([`write`]).

use super::*;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

/// Writes a random float32 checkpoint (width 16, a transformer and a Mamba block, two bands;
/// `causal`: the streaming form) with its configuration in the metadata, as the file `path`.
pub fn write(path: &Path, causal: bool) {
    let w = 16usize;
    let cfg = serde_json::json!({
        "width": w, "block_types": ["transformer", "mamba"], "num_heads": 2, "n_fft": 64, "hop_length": 16,
        "sample_rate": 1600, "band_plan": [[100, 400], [200, 800]], "correction_bound": 0.5,
        "chunk_seconds": 0.4, "overlap_seconds": 0.1, "exclusive_self_attention": true, "exclusive_axes": "time",
        "mamba_state": 4, "mamba_conv": 4, "mamba_expand": 2, "causal": causal,
        "lookahead_frames": if causal { 1 } else { 0 }, "lookahead_frames_choices": if causal { vec![0, 1] } else { vec![] },
        "attention_window_frames": if causal { 12 } else { 0 },
    });
    let c: IsolatorConfig = serde_json::from_value(cfg.clone()).unwrap();
    let edges = band_edges(&c);
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut s = 7u64 + causal as u64;
    let mut rnd = |shape: Vec<usize>, scale: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| lcg(&mut s) * scale).collect();
        (shape, v)
    };
    let put = |t: &mut Vec<(String, Vec<usize>, Vec<f32>)>, name: &str, (shape, v): (Vec<usize>, Vec<f32>)| {
        t.push((name.to_string(), shape, v));
    };
    let ln = |t: &mut Vec<(String, Vec<usize>, Vec<f32>)>, p: &str, n: usize| {
        t.push((format!("{p}.weight"), vec![n], vec![1.0; n]));
        t.push((format!("{p}.bias"), vec![n], vec![0.0; n]));
    };
    for (b, &(st, e)) in edges.iter().enumerate() {
        let n_in = 2 * (e - st);
        ln(&mut t, &format!("encoders.{b}.0"), n_in);
        put(&mut t, &format!("encoders.{b}.1.weight"), rnd(vec![w, n_in], 0.5));
        put(&mut t, &format!("encoders.{b}.1.bias"), rnd(vec![w], 0.1));
        ln(&mut t, &format!("denoise_decoder.heads.{b}.0"), w);
        put(&mut t, &format!("denoise_decoder.heads.{b}.1.weight"), rnd(vec![w, w], 0.5));
        put(&mut t, &format!("denoise_decoder.heads.{b}.1.bias"), rnd(vec![w], 0.1));
        put(
            &mut t,
            &format!("denoise_decoder.heads.{b}.3.weight"),
            rnd(vec![4 * (e - st), w], 0.5),
        );
        put(&mut t, &format!("denoise_decoder.heads.{b}.3.bias"), rnd(vec![4 * (e - st)], 0.1));
    }
    put(&mut t, "band_embedding", rnd(vec![edges.len(), w], 0.1));
    if causal {
        put(&mut t, "lookahead_embedding.weight", rnd(vec![2, w], 0.1));
    }
    put(&mut t, "denoise_decoder.condition.weight", rnd(vec![2 * w, 2], 0.1));
    put(&mut t, "denoise_decoder.condition.bias", rnd(vec![2 * w], 0.1));
    let p = "blocks.0.time_transformer";
    ln(&mut t, &format!("{p}.norm1"), w);
    ln(&mut t, &format!("{p}.norm2"), w);
    for (n, o, i) in [
        ("attn.qkv", 3 * w, w),
        ("attn.proj", w, w),
        ("ffn.0", 4 * w, w),
        ("ffn.3", w, 4 * w),
    ] {
        put(&mut t, &format!("{p}.{n}.weight"), rnd(vec![o, i], 0.4));
        put(&mut t, &format!("{p}.{n}.bias"), rnd(vec![o], 0.1));
    }
    let p = "blocks.0.band_transformer";
    ln(&mut t, &format!("{p}.norm1"), w);
    ln(&mut t, &format!("{p}.norm2"), w);
    put(&mut t, &format!("{p}.self_attn.in_proj_weight"), rnd(vec![3 * w, w], 0.4));
    put(&mut t, &format!("{p}.self_attn.in_proj_bias"), rnd(vec![3 * w], 0.1));
    for (n, o, i) in [("self_attn.out_proj", w, w), ("linear1", 4 * w, w), ("linear2", w, 4 * w)] {
        put(&mut t, &format!("{p}.{n}.weight"), rnd(vec![o, i], 0.4));
        put(&mut t, &format!("{p}.{n}.bias"), rnd(vec![o], 0.1));
    }
    let inner = 2 * w;
    for (bm, causal_here) in [("time_mamba", causal), ("freq_mamba", false)] {
        let p = format!("blocks.1.{bm}");
        let dirs: &[&str] = if causal_here {
            &["forward_blocks"]
        } else {
            &["forward_blocks", "backward_blocks"]
        };
        for d in dirs {
            let q = format!("{p}.{d}");
            put(&mut t, &format!("{q}.in_proj.weight"), rnd(vec![2 * inner, w], 0.4));
            put(&mut t, &format!("{q}.conv1d.weight"), rnd(vec![inner, 1, 4], 0.5));
            put(&mut t, &format!("{q}.conv1d.bias"), rnd(vec![inner], 0.1));
            put(&mut t, &format!("{q}.x_proj.weight"), rnd(vec![1 + 2 * 4, inner], 0.4));
            put(&mut t, &format!("{q}.dt_proj.weight"), rnd(vec![inner, 1], 0.5));
            put(&mut t, &format!("{q}.dt_proj.bias"), rnd(vec![inner], 0.5));
            let a: Vec<f32> = (0..inner * 4).map(|i| ((i % 4) as f32 + 1.0).ln()).collect();
            t.push((format!("{q}.A_log"), vec![inner, 4], a));
            t.push((format!("{q}.D"), vec![inner], vec![1.0; inner]));
            put(&mut t, &format!("{q}.out_proj.weight"), rnd(vec![w, inner], 0.4));
        }
        let pin = if causal_here { w } else { 2 * w };
        put(&mut t, &format!("{p}.output_proj.weight"), rnd(vec![w, pin], 0.4));
        put(&mut t, &format!("{p}.output_proj.bias"), rnd(vec![w], 0.1));
        ln(&mut t, &format!("{p}.norm"), w);
    }
    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".into(),
        serde_json::json!({ "config": cfg.to_string(), "format": "inworld-voice-isolation" }),
    );
    let mut data = Vec::new();
    for (name, shape, vals) in &t {
        let start = data.len();
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut json = serde_json::to_vec(&header).unwrap();
    while !json.len().is_multiple_of(8) {
        json.push(b' ');
    }
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&json);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}
