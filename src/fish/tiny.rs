//! A tiny random Fish Audio tower (uniform noise from a fixed-seed generator: deterministic,
//! meaningless) for the tests of the tower and the loaders without a released one
//! ([`write_tower`], [`run_tower`]), and a codec decoder at the codec's fixed width
//! ([`write_codec`], [`run_codec`]).

use super::tower::{Tower, TowerConfig};
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use std::path::Path;

/// Writes a random tower (3 codebooks of 16 entries, 2 shared layers, width 16) into the folder
/// `dir`: `config.json` (its `audio_decoder_config`) and `model.safetensors`.
pub fn write_tower(dir: &Path) -> Result<()> {
    let j = serde_json::json!({
        "dim": 16, "intermediate_size": 32, "n_head": 4, "n_local_heads": 2, "head_dim": 8, "norm_eps": 1e-6,
        "rope_base": 10000.0, "rotary_percent": 0.5, "vocab_size": 16, "num_codebooks": 3,
        "shared_enrichment_layers": 2, "vq_backbone_codebooks": 1,
    });
    let cfg: TowerConfig = serde_json::from_value(j.clone())?;
    let mut seed = 11u64;
    let mut rnd = |shape: &[usize]| -> Vec<f32> {
        (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    };
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add = |n: String, shape: &[usize]| {
        let v = rnd(shape);
        t.push((n, shape.to_vec(), v));
    };
    let (d, mi, hd, v) = (cfg.dim, cfg.intermediate_size, cfg.head_dim, cfg.vocab_size);
    add("audio_decoder.codebook_embeddings.weight".into(), &[v * cfg.num_codebooks, d]);
    let layers = (0..cfg.shared_enrichment_layers)
        .map(|i| (format!("audio_decoder_mtp_shared.layers.{i}"), "semantic_embedding"))
        .chain((0..cfg.num_codebooks - 1).map(|i| (format!("audio_decoder_mtp.layers.{i}"), "codebook_embedding")));
    for (p, e) in layers {
        add(format!("{p}.{e}.weight"), &[v, d]);
        add(format!("{p}.eh_proj.weight"), &[d, 2 * d]);
        for n in [
            "enorm",
            "hnorm",
            "final_layernorm",
            "transformer_layer.attention_norm",
            "transformer_layer.ffn_norm",
        ] {
            add(format!("{p}.{n}.weight"), &[d]);
        }
        let a = format!("{p}.transformer_layer.attention");
        add(format!("{a}.q_norm.weight"), &[hd]);
        add(format!("{a}.k_norm.weight"), &[hd]);
        add(format!("{a}.wqkv.weight"), &[2 * cfg.n_head * hd + 2 * cfg.n_local_heads * hd, d]);
        add(format!("{a}.wo.weight"), &[d, cfg.n_head * hd]);
        let f = format!("{p}.transformer_layer.feed_forward");
        add(format!("{f}.w1.weight"), &[mi, d]);
        add(format!("{f}.w3.weight"), &[mi, d]);
        add(format!("{f}.w2.weight"), &[d, mi]);
    }
    for i in 0..cfg.num_codebooks - 1 {
        add(format!("audio_decoder_mtp.heads.{i}.weight"), &[v, d]);
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({ "audio_decoder_config": j }).to_string(),
    )?;
    crate::cellgemma::tiny::write_safetensors(&dir.join("model.safetensors"), &t)
}

/// Loads the tower of the folder `dir` ([`write_tower`]) on the CPU and runs it on three rows
/// (two audio frames and a text row) and a decoding step.
pub fn run_tower(dir: &Path) -> Result<()> {
    let j = crate::config::read_config(&dir.join("config.json"))?;
    let cfg: TowerConfig = serde_json::from_value(j["audio_decoder_config"].clone())?;
    cfg.check()?;
    let files = ModelFiles::open_file(&dir.join("model.safetensors"), true)?;
    let tower = Tower::load(cfg, &files, Quant::Bf16)?;
    let c = &tower.cfg;
    let codes: Vec<u32> = (0..c.num_codebooks as u32).map(|i| i % c.vocab_size as u32).collect();
    let hidden: Vec<f32> = (0..4 * c.dim).map(|i| (i % 11) as f32 * 0.1 - 0.5).collect();
    let rows: Vec<Option<&[u32]>> = vec![Some(&codes), Some(&codes), None];
    let next: Vec<Option<&[u32]>> = vec![Some(&codes), None, Some(&codes)];
    let mut st = tower.new_state();
    crate::gpu::on_cpu(|| {
        tower.prefill(&mut st, &hidden[..3 * c.dim], &rows, &next);
        tower.step(&mut st, &hidden[3 * c.dim..], None, Some(0), &mut |_, _| 0);
    });
    Ok(())
}

/// Writes a tiny codec into the file `path` (safetensors in `codec.pth`'s naming): its
/// fixed parts at their fixed sizes (the 1024-wide latent and the transposed convolutions and
/// ConvNeXt blocks at that width, 64-wide heads, rates 8, 8, 4, 2 and 2, 2, dilations 1, 3, 9,
/// 7-tap kernels) and the rest small: a semantic codebook of 32 entries and two residual ones
/// of 16, entries of 8, one post-module layer with a feed-forward of 64, ConvNeXt MLPs of 64,
/// a DAC decoder from 32 channels; and the encoder, a DAC encoder from 2 channels with the
/// quantizer's downsampling and one pre-module layer at the fixed width. About 35 MB in bf16:
/// [`run_codec`] decodes and encodes.
pub fn write_codec(path: &Path) -> Result<()> {
    let (l, ffn, mlp) = (1024usize, 64usize, 64usize);
    let mut t = crate::flux::tiny::Tensors::new(0xf15);
    let w = |t: &mut crate::flux::tiny::Tensors, n: &str, shape: &[usize], bias: usize| {
        let fan: usize = shape[1..].iter().product();
        t.add(&format!("{n}.weight"), shape, 2.0 / (fan as f32).sqrt(), 0.0);
        t.add(&format!("{n}.bias"), &[bias], 0.1, 0.0);
    };
    let cb = |t: &mut crate::flux::tiny::Tensors, p: &str, n: usize| {
        t.add(&format!("{p}.codebook.weight"), &[n, 8], 1.0, 0.0);
        w(t, &format!("{p}.out_proj"), &[l, 8, 1], l);
        w(t, &format!("{p}.in_proj"), &[8, l, 1], 8);
    };
    cb(&mut t, "quantizer.semantic_quantizer.quantizers.0", 32);
    for i in 0..2 {
        cb(&mut t, &format!("quantizer.quantizer.quantizers.{i}"), 16);
    }
    let pm = "quantizer.post_module";
    t.add(&format!("{pm}.norm.weight"), &[l], 0.2, 1.0);
    let lp = format!("{pm}.layers.0");
    let m = |t: &mut crate::flux::tiny::Tensors, n: &str, o: usize, i: usize| t.add(n, &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    for n in ["attention_norm.weight", "ffn_norm.weight"] {
        t.add(&format!("{lp}.{n}"), &[l], 0.2, 1.0);
    }
    for n in ["attention_layer_scale.gamma", "ffn_layer_scale.gamma"] {
        t.add(&format!("{lp}.{n}"), &[l], 0.2, 0.3);
    }
    m(&mut t, &format!("{lp}.attention.wqkv.weight"), 3 * l, l);
    m(&mut t, &format!("{lp}.attention.wo.weight"), l, l);
    m(&mut t, &format!("{lp}.feed_forward.w1.weight"), ffn, l);
    m(&mut t, &format!("{lp}.feed_forward.w3.weight"), ffn, l);
    m(&mut t, &format!("{lp}.feed_forward.w2.weight"), l, ffn);
    for i in 0..2 {
        let p = format!("quantizer.upsample.{i}");
        w(&mut t, &format!("{p}.0.conv"), &[l, l, 2], l);
        let c = format!("{p}.1");
        w(&mut t, &format!("{c}.dwconv.conv"), &[l, 1, 7], l);
        t.add(&format!("{c}.norm.weight"), &[l], 0.2, 1.0);
        t.add(&format!("{c}.norm.bias"), &[l], 0.1, 0.0);
        w(&mut t, &format!("{c}.pwconv1"), &[mlp, l], mlp);
        w(&mut t, &format!("{c}.pwconv2"), &[l, mlp], l);
        t.add(&format!("{c}.gamma"), &[l], 0.2, 0.3);
    }
    let mut c = 32usize;
    w(&mut t, "decoder.model.0.conv", &[c, l, 7], c);
    for (i, s) in [8usize, 8, 4, 2].into_iter().enumerate() {
        let p = format!("decoder.model.{}.block", i + 1);
        t.add(&format!("{p}.0.alpha"), &[1, c, 1], 0.2, 1.0);
        // (A transposed kernel: `[in, out, k]`, the bias per output.)
        w(&mut t, &format!("{p}.1.conv"), &[c, c / 2, 2 * s], c / 2);
        c /= 2;
        for j in 0..3 {
            let r = format!("{p}.{}.block", j + 2);
            t.add(&format!("{r}.0.alpha"), &[1, c, 1], 0.2, 1.0);
            w(&mut t, &format!("{r}.1.conv"), &[c, c, 7], c);
            t.add(&format!("{r}.2.alpha"), &[1, c, 1], 0.2, 1.0);
            w(&mut t, &format!("{r}.3.conv"), &[c, c, 1], c);
        }
    }
    t.add("decoder.model.5.alpha", &[1, c, 1], 0.2, 1.0);
    w(&mut t, "decoder.model.6.conv", &[1, c, 7], 1);
    // The encoder: from 2 channels doubling at each block (rates 2, 4, 8, 8) to the latent,
    // the quantizer's downsampling and its pre-module (one layer).
    let mut c = 2usize;
    w(&mut t, "encoder.block.0.conv", &[c, 1, 7], c);
    for (i, s) in [2usize, 4, 8, 8].into_iter().enumerate() {
        let p = format!("encoder.block.{}.block", i + 1);
        for j in 0..3 {
            let r = format!("{p}.{j}.block");
            t.add(&format!("{r}.0.alpha"), &[1, c, 1], 0.2, 1.0);
            w(&mut t, &format!("{r}.1.conv"), &[c, c, 7], c);
            t.add(&format!("{r}.2.alpha"), &[1, c, 1], 0.2, 1.0);
            w(&mut t, &format!("{r}.3.conv"), &[c, c, 1], c);
        }
        t.add(&format!("{p}.3.alpha"), &[1, c, 1], 0.2, 1.0);
        w(&mut t, &format!("{p}.4.conv"), &[2 * c, c, 2 * s], 2 * c);
        c *= 2;
    }
    t.add("encoder.block.5.alpha", &[1, c, 1], 0.2, 1.0);
    w(&mut t, "encoder.block.6.conv", &[l, c, 3], l);
    for i in 0..2 {
        let p = format!("quantizer.downsample.{i}");
        w(&mut t, &format!("{p}.0.conv"), &[l, l, 2], l);
        let c = format!("{p}.1");
        w(&mut t, &format!("{c}.dwconv.conv"), &[l, 1, 7], l);
        t.add(&format!("{c}.norm.weight"), &[l], 0.2, 1.0);
        t.add(&format!("{c}.norm.bias"), &[l], 0.1, 0.0);
        w(&mut t, &format!("{c}.pwconv1"), &[mlp, l], mlp);
        w(&mut t, &format!("{c}.pwconv2"), &[l, mlp], l);
        t.add(&format!("{c}.gamma"), &[l], 0.2, 0.3);
    }
    let pm = "quantizer.pre_module";
    t.add(&format!("{pm}.norm.weight"), &[l], 0.2, 1.0);
    let lp = format!("{pm}.layers.0");
    for n in ["attention_norm.weight", "ffn_norm.weight"] {
        t.add(&format!("{lp}.{n}"), &[l], 0.2, 1.0);
    }
    for n in ["attention_layer_scale.gamma", "ffn_layer_scale.gamma"] {
        t.add(&format!("{lp}.{n}"), &[l], 0.2, 0.3);
    }
    m(&mut t, &format!("{lp}.attention.wqkv.weight"), 3 * l, l);
    m(&mut t, &format!("{lp}.attention.wo.weight"), l, l);
    m(&mut t, &format!("{lp}.feed_forward.w1.weight"), ffn, l);
    m(&mut t, &format!("{lp}.feed_forward.w3.weight"), ffn, l);
    m(&mut t, &format!("{lp}.feed_forward.w2.weight"), l, ffn);
    crate::bagel::tiny::write_bf16(path, &t.list)
}

/// Loads [`write_codec`]'s file `path` on the CPU, decodes three frames and encodes a frame
/// and a half of a tone.
pub fn run_codec(path: &Path) -> Result<()> {
    let c = super::codec::Codec::load(path)?;
    let n = c.n_codebooks();
    let codes: Vec<u32> = (0..3 * n).map(|i| (i * 7 % 16) as u32).collect();
    crate::gpu::on_cpu(|| c.decode(&codes))?;
    let tone: Vec<f32> = (0..3072).map(|i| 0.3 * (i as f32 * 0.06).sin()).collect();
    let codes = crate::gpu::on_cpu(|| c.encode(&tone))?;
    if codes.len() != 2 * n {
        anyhow::bail!("{} codes for two frames of {n}", codes.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    /// The codec's decoder at its fixed width loads and decodes.
    #[test]
    fn tiny_codec_decodes() {
        let dir = crate::testdir::path("fish-codec");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("codec.safetensors");
        super::write_codec(&p).unwrap();
        super::run_codec(&p).unwrap();
    }
}
