//! A tiny random ArkTTS language model (the slow and the fast transformer; uniform noise from a
//! fixed-seed generator: deterministic, meaningless) for the tests of the loaders without a
//! released checkpoint: [`write`] writes `config.json` and `model.safetensors`, [`run`] loads
//! them on the CPU and runs a row through the slow transformer and a frame through the fast one.

use super::lm::{Lm, LmConfig};
use crate::flux::tiny::Tensors;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Writes the model into the folder `dir`: width 32 (4 heads of 8 over 2 KV heads), two slow
/// and one fast layer, 3 codebooks of 16 codes whose semantic tokens are ids 40..=55 of 64.
pub fn write(dir: &Path) -> Result<()> {
    let (d, nh, nkv, hd, inter, vocab, cs, nc) = (32, 4, 2, 8, 48, 64, 16, 3);
    let cfg = json!({
        "vocab_size": vocab, "dim": d, "n_layer": 2, "n_head": nh, "n_local_heads": nkv, "head_dim": hd,
        "intermediate_size": inter, "max_seq_len": 64, "rope_base": 10000.0, "norm_eps": 1e-6,
        "attention_qkv_bias": true, "codebook_size": cs, "num_codebooks": nc, "semantic_begin_id": 40,
        "semantic_end_id": 40 + cs - 1, "n_fast_layer": 1, "fast_dim": d, "fast_n_head": nh,
        "fast_n_local_heads": nkv, "fast_head_dim": hd, "fast_intermediate_size": inter,
        "fast_attention_qkv_bias": false, "eos_token_id": 2, "codec_filename": "codec.pth",
        "codec_sample_rate": 44100, "codec_frame_size": 2048,
    });
    let mut t = Tensors::new(0xa7);
    let w = |t: &mut Tensors, n: &str, o: usize, i: usize| t.add(n, &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    let qkv = (nh + 2 * nkv) * hd;
    for (p, n, bias) in [("layers", 2, true), ("fast_layers", 1, false)] {
        for i in 0..n {
            let b = format!("{p}.{i}");
            t.add(&format!("{b}.attention_norm.weight"), &[d], 0.2, 1.0);
            t.add(&format!("{b}.ffn_norm.weight"), &[d], 0.2, 1.0);
            w(&mut t, &format!("{b}.attention.wqkv.weight"), qkv, d);
            if bias {
                t.add(&format!("{b}.attention.wqkv.bias"), &[qkv], 0.1, 0.0);
            }
            w(&mut t, &format!("{b}.attention.wo.weight"), d, nh * hd);
            w(&mut t, &format!("{b}.feed_forward.w1.weight"), inter, d);
            w(&mut t, &format!("{b}.feed_forward.w3.weight"), inter, d);
            w(&mut t, &format!("{b}.feed_forward.w2.weight"), d, inter);
        }
    }
    t.add("embeddings.weight", &[vocab, d], 0.6, 0.0);
    t.add("codebook_embeddings.weight", &[cs * nc, d], 0.6, 0.0);
    t.add("fast_embeddings.weight", &[cs, d], 0.6, 0.0);
    w(&mut t, "fast_output.weight", cs, d);
    t.add("norm.weight", &[d], 0.2, 1.0);
    t.add("fast_norm.weight", &[d], 0.2, 1.0);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    crate::bagel::tiny::write_bf16(&dir.join("model.safetensors"), &t.list)
}

/// Loads [`write`]'s folder `dir` on the CPU (the config as the model reads it) and runs a text
/// row and a semantic row through the slow transformer, then a frame through the fast one.
pub fn run(dir: &Path) -> Result<()> {
    let cfg: LmConfig = crate::config::read_config_as(&dir.join("config.json"))?;
    let files = ModelFiles::open(dir, true)?;
    let lm = Lm::load(&files, cfg)?;
    let c = &lm.cfg;
    let mut rows = vec![0u32; 2 * (c.num_codebooks + 1)];
    rows[0] = 1;
    rows[c.num_codebooks + 1] = c.semantic_begin_id;
    crate::gpu::on_cpu(|| -> Result<()> {
        let mut cache = lm.new_cache();
        let (_, hidden) = lm.slow(&mut cache, &rows, 2)?;
        let mut fast = lm.new_fast_cache();
        lm.fast_begin(&mut fast, &hidden);
        for code in 0..c.num_codebooks.saturating_sub(1) {
            lm.fast_step(&mut fast, code as u32 % c.codebook_size.max(1) as u32)?;
        }
        Ok(())
    })
}

/// Writes a tiny codec into the file `path` (a safetensors file in `codec.pth`'s naming): the
/// codec's fixed parts at their fixed sizes (64-wide heads, strides 2, 4, 8 and 8, dilations 1,
/// 3 and 9, 7-tap kernels, 8-wide codes) and the rest small: a latent of 64 (one head), one
/// post-module layer, `codebooks` codebooks of 16 codes, a decoder from 32 channels halving at
/// each block; the encoder the mirror image, from 2 channels doubling at each block, with the
/// quantizer's downsampling and a pre-module of one layer. [`run_codec`] decodes and encodes.
pub fn write_codec(path: &Path, codebooks: usize) -> Result<()> {
    let (d, inter, codes) = (64usize, 96usize, 16usize);
    let mut t = Tensors::new(0xc0de);
    let w = |t: &mut Tensors, n: &str, shape: &[usize]| {
        let fan: usize = shape[1..].iter().product();
        t.add(&format!("{n}.weight"), shape, 2.0 / (fan as f32).sqrt(), 0.0);
        t.add(&format!("{n}.bias"), &[shape[0]], 0.1, 0.0);
    };
    let vq = |t: &mut Tensors, p: &str| {
        t.add(&format!("{p}.codebook.weight"), &[codes, 8], 1.0, 0.0);
        w(t, &format!("{p}.out_proj"), &[d, 8, 1]);
        w(t, &format!("{p}.in_proj"), &[8, d, 1]);
    };
    vq(&mut t, "quantizer.semantic_quantizer.quantizers.0");
    for i in 0..codebooks - 1 {
        vq(&mut t, &format!("quantizer.quantizer.quantizers.{i}"));
    }
    let m = |t: &mut Tensors, n: &str, o: usize, i: usize| t.add(n, &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    // The post-module, and the encoder's pre-module the same.
    for pm in ["quantizer.post_module", "quantizer.pre_module"] {
        t.add(&format!("{pm}.norm.weight"), &[d], 0.2, 1.0);
        let l = format!("{pm}.layers.0");
        for n in ["attention_norm.weight", "ffn_norm.weight"] {
            t.add(&format!("{l}.{n}"), &[d], 0.2, 1.0);
        }
        for n in ["attention_layer_scale.gamma", "ffn_layer_scale.gamma"] {
            t.add(&format!("{l}.{n}"), &[d], 0.2, 0.5);
        }
        m(&mut t, &format!("{l}.attention.wqkv.weight"), 3 * d, d);
        m(&mut t, &format!("{l}.attention.wo.weight"), d, d);
        m(&mut t, &format!("{l}.feed_forward.w1.weight"), inter, d);
        m(&mut t, &format!("{l}.feed_forward.w3.weight"), inter, d);
        m(&mut t, &format!("{l}.feed_forward.w2.weight"), d, inter);
    }
    let convnext = |t: &mut Tensors, c: &str| {
        w(t, &format!("{c}.dwconv.conv"), &[d, 1, 7]);
        t.add(&format!("{c}.norm.weight"), &[d], 0.2, 1.0);
        t.add(&format!("{c}.norm.bias"), &[d], 0.1, 0.0);
        w(t, &format!("{c}.pwconv1"), &[4 * d, d]);
        w(t, &format!("{c}.pwconv2"), &[d, 4 * d]);
        t.add(&format!("{c}.gamma"), &[d], 0.2, 0.5);
    };
    for i in 0..2 {
        let p = format!("quantizer.upsample.{i}");
        w(&mut t, &format!("{p}.0.conv"), &[d, d, 2]);
        convnext(&mut t, &format!("{p}.1"));
        let p = format!("quantizer.downsample.{i}");
        w(&mut t, &format!("{p}.0.conv"), &[d, d, 2]);
        convnext(&mut t, &format!("{p}.1"));
    }
    let mut c = 32usize;
    w(&mut t, "decoder.model.0.conv", &[c, d, 7]);
    for (i, s) in [8usize, 8, 4, 2].into_iter().enumerate() {
        let p = format!("decoder.model.{}.block", i + 1);
        t.add(&format!("{p}.0.alpha"), &[1, c, 1], 0.2, 1.0);
        // (A transposed kernel: `[in, out, k]`, the bias per output.)
        t.add(
            &format!("{p}.1.conv.weight"),
            &[c, c / 2, 2 * s],
            2.0 / ((c * s) as f32).sqrt(),
            0.0,
        );
        t.add(&format!("{p}.1.conv.bias"), &[c / 2], 0.1, 0.0);
        c /= 2;
        for j in 0..3 {
            let r = format!("{p}.{}.block", j + 2);
            t.add(&format!("{r}.0.alpha"), &[1, c, 1], 0.2, 1.0);
            w(&mut t, &format!("{r}.1.conv"), &[c, c, 7]);
            t.add(&format!("{r}.2.alpha"), &[1, c, 1], 0.2, 1.0);
            w(&mut t, &format!("{r}.3.conv"), &[c, c, 1]);
        }
    }
    t.add("decoder.model.5.alpha", &[1, c, 1], 0.2, 1.0);
    w(&mut t, "decoder.model.6.conv", &[1, c, 7]);
    // The encoder: from 2 channels doubling at each block to the latent.
    let mut c = 2usize;
    w(&mut t, "encoder.block.0.conv", &[c, 1, 7]);
    for (i, s) in [2usize, 4, 8, 8].into_iter().enumerate() {
        let p = format!("encoder.block.{}.block", i + 1);
        for j in 0..3 {
            let r = format!("{p}.{j}.block");
            t.add(&format!("{r}.0.alpha"), &[1, c, 1], 0.2, 1.0);
            w(&mut t, &format!("{r}.1.conv"), &[c, c, 7]);
            t.add(&format!("{r}.2.alpha"), &[1, c, 1], 0.2, 1.0);
            w(&mut t, &format!("{r}.3.conv"), &[c, c, 1]);
        }
        t.add(&format!("{p}.3.alpha"), &[1, c, 1], 0.2, 1.0);
        w(&mut t, &format!("{p}.4.conv"), &[2 * c, c, 2 * s]);
        c *= 2;
    }
    t.add("encoder.block.5.alpha", &[1, c, 1], 0.2, 1.0);
    w(&mut t, "encoder.block.6.conv", &[d, c, 3]);
    t.write(path)
}

/// Loads [`write_codec`]'s file `path` (3 codebooks) on the CPU, decodes three frames, whole
/// and in windows, and encodes a frame and a half of a tone.
pub fn run_codec(path: &Path) -> Result<()> {
    crate::gpu::on_cpu(|| -> Result<()> {
        let c = super::codec::Codec::load(path, 3, 44100, 2048)?;
        let codes: Vec<u32> = (0..9).map(|i| (i * 7 % 16) as u32).collect();
        c.decode(&codes, 3)?;
        c.decode_windows(&codes, 3, 1, 4)?;
        let tone: Vec<f32> = (0..3072).map(|i| 0.3 * (i as f32 * 0.06).sin()).collect();
        let (codes, frames) = c.encode(&tone)?;
        if (codes.len(), frames) != (6, 2) {
            anyhow::bail!("{} codes for {frames} frames", codes.len());
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tiny codec loads and decodes.
    #[test]
    fn tiny_codec_decodes() {
        let dir = crate::testdir::path("arktts-codec");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("codec.safetensors");
        write_codec(&p, 3).unwrap();
        run_codec(&p).unwrap();
    }

    /// A codec named by a path that leaves the model's folder is refused (the sweeps cannot set
    /// strings).
    #[test]
    fn codec_paths_outside_the_folder_are_errors() {
        let dir = crate::testdir::path("arktts-codec-name");
        write(&dir).unwrap();
        let base: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        for name in ["../codec.pth", "/etc/passwd", "voices/../../codec.pth", ""] {
            let mut cfg = base.clone();
            cfg["codec_filename"] = json!(name);
            std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
            assert!(run(&dir).is_err(), "{name:?}");
        }
    }
}
