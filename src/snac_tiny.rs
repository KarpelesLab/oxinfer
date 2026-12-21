//! A tiny random SNAC decoder (uniform noise from a fixed-seed generator: deterministic,
//! meaningless) for the tests of the codec, the speech models that use it and the loaders
//! without the real one ([`write`]).

use std::path::Path;

/// A random SNAC decoder with the 24 kHz model's layout (three codebooks of 4096 codes,
/// rates 8 8 4 2, noise blocks) and 64 decoder channels, written into the folder `dir`
/// (`config.json`, `model.safetensors`).
pub fn write(dir: &Path) {
    let (latent, dd, cd, cs) = (32usize, 64usize, 8usize, 4096usize);
    let rates = [8usize, 8, 4, 2];
    let cfg = serde_json::json!({
        "sampling_rate": 24000, "encoder_dim": 4, "encoder_rates": [2, 4, 8, 8], "latent_dim": latent,
        "decoder_dim": dd, "decoder_rates": rates, "attn_window_size": null, "codebook_size": cs,
        "codebook_dim": cd, "vq_strides": [4, 2, 1], "noise": true, "depthwise": true,
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut seed = 77u64;
    let mut rnd = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * scale
            })
            .collect()
    };
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add = |n: String, shape: &[usize], scale: f32| {
        let v = rnd(shape.iter().product(), scale);
        t.push((n, shape.to_vec(), v));
    };
    for i in 0..3 {
        let q = format!("quantizer.quantizers.{i}");
        add(format!("{q}.codebook.weight"), &[cs, cd], 2.0);
        add(format!("{q}.out_proj.weight"), &[latent, cd, 1], 1.0);
        add(format!("{q}.out_proj.bias"), &[latent], 0.2);
    }
    add("decoder.model.0.weight".into(), &[latent, 1, 7], 1.0);
    add("decoder.model.0.bias".into(), &[latent], 0.2);
    add("decoder.model.1.weight".into(), &[dd, latent, 1], 0.6);
    add("decoder.model.1.bias".into(), &[dd], 0.2);
    let mut c = dd;
    for (bi, &s) in rates.iter().enumerate() {
        let (b, co) = (format!("decoder.model.{}.block", bi + 2), c / 2);
        add(format!("{b}.0.alpha"), &[1, c, 1], 2.0);
        add(format!("{b}.1.weight"), &[c, co, 2 * s], 0.6);
        add(format!("{b}.1.bias"), &[co], 0.2);
        add(format!("{b}.2.linear.weight"), &[co, co, 1], 0.6);
        for j in 0..3 {
            let r = format!("{b}.{}.block", 3 + j);
            add(format!("{r}.0.alpha"), &[1, co, 1], 2.0);
            add(format!("{r}.1.weight"), &[co, 1, 7], 1.0);
            add(format!("{r}.1.bias"), &[co], 0.2);
            add(format!("{r}.2.alpha"), &[1, co, 1], 2.0);
            add(format!("{r}.3.weight"), &[co, co, 1], 0.6);
            add(format!("{r}.3.bias"), &[co], 0.2);
        }
        c = co;
    }
    add("decoder.model.6.alpha".into(), &[1, c, 1], 2.0);
    add("decoder.model.7.weight".into(), &[1, c, 7], 1.0);
    add("decoder.model.7.bias".into(), &[1], 0.2);
    crate::cellgemma::tiny::write_safetensors(&dir.join("model.safetensors"), &t).unwrap();
}
