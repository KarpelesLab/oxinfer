//! A tiny random Nemotron image tokenizer (a 2-block ViT encoder and decoder, uniform noise from a
//! fixed-seed generator rounded to bf16: deterministic, meaningless) for the tests of the
//! tokenizer and the loaders without a released one ([`write_vit`], [`run_vit`]).

use super::vit::{Precision, Vit, VitConfig};
use anyhow::Result;
use serde_json::Value;
use std::path::Path;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

// The tiny random tokenizer: width 32 (2 heads of 16), 2 blocks, 4x4 patches, 64 codes of 8.
pub const W: usize = 32;
pub const HEADS: usize = 2;
pub const LAYERS: usize = 2;
pub const P: usize = 4;
pub const NE: usize = 64;
pub const ED: usize = 8;
pub const FFN: usize = 48;

/// The tokenizer's `config.json`.
pub fn config() -> Value {
    serde_json::json!({
        "model_type": "l24sq_vit", "patch_size": P, "width": W, "layers": LAYERS, "heads": HEADS,
        "mlp_ratio": 4.0, "use_ffn_output": true, "dim_ffn_output": FFN, "n_embed": NE, "embed_dim": ED,
        "l2_norm": true, "vit_rope_theta": 10000.0, "zero_mean": true, "clamp_range": [-1.0, 1.0],
    })
}

/// The checkpoint's tensors, rounded to bf16 (as written).
pub fn tensors(mlp: usize) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let mut s = 7u64;
    let mut t = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, scale: f32, s: &mut u64| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| half::bf16::from_f32(lcg(s) * scale).to_f32()).collect();
        t.push((name, shape, v));
    };
    for half in ["encoder", "decoder"] {
        for l in 0..LAYERS {
            let b = format!("{half}.blocks.{l}.");
            for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                add(format!("{b}attn.{n}.weight"), vec![W, W], 0.4, &mut s);
            }
            add(format!("{b}mlp.gate_proj.weight"), vec![mlp, W], 0.4, &mut s);
            add(format!("{b}mlp.up_proj.weight"), vec![mlp, W], 0.4, &mut s);
            add(format!("{b}mlp.down_proj.weight"), vec![W, mlp], 0.2, &mut s);
            add(format!("{b}norm1.weight"), vec![W], 2.0, &mut s);
            add(format!("{b}norm2.weight"), vec![W], 2.0, &mut s);
        }
        add(format!("{half}.norm.weight"), vec![W], 2.0, &mut s);
    }
    add("encoder.patch_embed.weight".into(), vec![W, 3, P, P], 0.3, &mut s);
    add("encoder.patch_embed.bias".into(), vec![W], 0.3, &mut s);
    add("decoder.ffn.0.weight".into(), vec![FFN, W], 0.4, &mut s);
    add("decoder.ffn.0.bias".into(), vec![FFN], 0.4, &mut s);
    add("decoder.conv_out.weight".into(), vec![3 * P * P, FFN], 0.4, &mut s);
    add("decoder.conv_out.bias".into(), vec![3 * P * P], 0.2, &mut s);
    add("quant_embed.weight".into(), vec![ED, W], 0.4, &mut s);
    add("quant_embed.bias".into(), vec![ED], 0.1, &mut s);
    add("post_quant_embed.weight".into(), vec![W, ED], 0.8, &mut s);
    add("post_quant_embed.bias".into(), vec![W], 0.1, &mut s);
    add("quantize.embedding.weight".into(), vec![NE, ED], 1.0, &mut s);
    t
}

/// Writes the tokenizer into the folder `dir` (`config.json`, `model.safetensors`).
pub fn write_vit(dir: &Path) -> Result<()> {
    let cfg = VitConfig::from_json(&config())?;
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), config().to_string())?;
    crate::cellgemma::tiny::write_safetensors(&dir.join("model.safetensors"), &tensors(cfg.mlp))
}

/// Loads the tokenizer of the folder `dir` on the CPU, encodes a 12 x 8 picture and decodes its
/// codes.
pub fn run_vit(dir: &Path) -> Result<()> {
    let cfg = VitConfig::from_json(&crate::config::read_config(&dir.join("config.json"))?)?;
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let vit = Vit::load(cfg, &files, Precision::Bf16, true, true)?;
    let (h, w) = (12, 8);
    let px: Vec<f32> = (0..3 * h * w).map(|i| (i % 13) as f32 / 6.5 - 1.0).collect();
    crate::gpu::on_cpu(|| -> Result<()> {
        let (codes, grid) = vit.encode(&px, h, w)?;
        vit.decode(&codes, grid)?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    /// A manifest whose visual range ends before it starts, or holds a framing token, is an
    /// error, not an underflow sizing the codebook.
    #[test]
    fn manifests_with_bad_ranges_are_errors() {
        let dir = crate::testdir::path("nemotron-image-manifest");
        std::fs::create_dir_all(&dir).unwrap();
        for (start, end, row) in [(200u32, 100u32, 50u32), (100, 100, 50), (100, 200, 150)] {
            let m = serde_json::json!({"unitron_token_ranges": {
                "framing": {"<|img_start|>": 48, "<|img_end|>": 49, "<|vis_row|>": row},
                "vision": {"start_id": start, "end_id": end},
            }});
            std::fs::write(dir.join("unitron_extension_manifest.json"), m.to_string()).unwrap();
            let v = super::super::Vocab::from_manifest(&dir, 2);
            assert!(v.is_err(), "{start}..{end} row {row}: {v:?}");
        }
    }
}
