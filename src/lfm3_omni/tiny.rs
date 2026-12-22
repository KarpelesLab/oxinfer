//! The configuration of a tiny LFM3-Omni (the released `config.json`'s keys, small sizes) for
//! the tests of the parsers without a released checkpoint: [`write_config`] writes it,
//! [`run_config`] reads it as the model's loaders do (the model, the depth decoder, the audio
//! encoder and the vision tower's settings, the codec's); [`write_parts`] adds random weights
//! (uniform noise from a fixed-seed generator) for the audio encoder, the vision tower and the
//! speech head, and [`run_parts`] loads them on the CPU and runs each once; [`write_codec`]
//! writes the codec's decoder at its backbone's fixed released sizes (512 wide), [`run_codec`]
//! decodes with it.

use super::OmniConfig;
use super::audio::EncoderConfig;
use super::vision::VisionConfig;
use crate::flux::tiny::Tensors;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Writes `config.json` into the folder `dir`.
pub fn write_config(dir: &Path) -> Result<()> {
    let encoder = json!({
        "conv_channels": 8, "hidden_size": 32, "num_mel_bins": 16, "sliding_window": 4,
        "model_type": "lfm3_omni_encoder",
        "text_config": {
            "model_type": "lfm2", "block_auto_adjust_ff_dim": true, "block_ffn_dim_multiplier": 1.0,
            "block_multiple_of": 16, "conv_L_cache": 3, "conv_bias": false, "hidden_size": 32,
            "intermediate_size": 96, "layer_types": ["conv", "full_attention"], "norm_eps": 1e-5,
            "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2,
            "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        },
    });
    let depth = json!({
        "model_type": "lfm3", "head_dim": 8, "hidden_size": 32, "intermediate_size": 48,
        "layer_types": ["full_attention", "full_attention"], "norm_eps": 1e-5, "num_attention_heads": 4,
        "num_hidden_layers": 2, "num_key_value_heads": 2, "use_sandwich_norm": false,
        "rope_parameters": {"full_attention": {"partial_rotary_factor": 1.0, "rope_theta": 1000000.0, "rope_type": "default"}},
    });
    let text = json!({
        "model_type": "lfm3", "head_dim": 16, "hidden_size": 64, "intermediate_size": 96,
        "layer_types": ["conv", "full_attention"], "num_attention_heads": 4, "num_hidden_layers": 2,
        "num_key_value_heads": 2, "vocab_size": 80,
    });
    let vision = json!({
        "conv_kernel_size": 3, "hidden_size": 32, "in_channels": 3, "intermediate_size": 48,
        "layer_types": ["conv", "full_attention"], "model_type": "lfm3_vl_vision", "norm_eps": 1e-5,
        "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2, "patch_size": 4,
        "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "axial"}, "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    });
    let mut cfg = json!({
        "model_type": "lfm3_omni",
        "audio_token_id": 60, "audio_out_token_id": 61, "audio_start_token_id": 62, "image_token_id": 63,
        "video_token_id": 64, "mixed_start_token_id": 65, "text_end_token_id": 66, "audio_eos_code": 16,
        "codebook_size": 17, "num_codebooks": 4, "maskgit_schedule": [2, 2], "interleaved_n_text": 6,
        "interleaved_n_audio": 12, "downsample_factor": 2, "projector_bias": true, "projector_hidden_act": "gelu",
        "projector_hidden_size": 48, "projector_layer_norm_eps": 1e-6,
    });
    cfg["audio_encoder_config"] = encoder;
    cfg["depth_config"] = depth;
    cfg["text_config"] = text;
    cfg["vision_config"] = vision;
    std::fs::create_dir_all(dir.join(super::CODEC_DIR))?;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    let codec = json!({
        "model_type": "liquid_codec", "encoder_dim": 512, "quantizer_dim": 256, "fsq_levels": [8, 7, 6, 6],
        "n_q": 4, "stft_n_fft": 1280, "stft_win_length": 1280, "stft_hop_length": 320, "stft_frame_stack": 6,
        "decoder_window": 30, "sampling_rate": 24000,
    });
    std::fs::write(dir.join(super::CODEC_DIR).join("config.json"), codec.to_string())?;
    Ok(())
}

/// Reads [`write_config`]'s folder `dir` as the loaders do.
pub fn run_config(dir: &Path) -> Result<()> {
    let c = OmniConfig::load(dir)?;
    EncoderConfig::from_json(&c.raw["audio_encoder_config"])?;
    VisionConfig::from_json(&c.raw)?;
    crate::config::QwenConfig::load(dir)?;
    super::codec::CodecConfig::load(&dir.join(super::CODEC_DIR))?;
    Ok(())
}

/// The layers of an LFM stack (`p` ends with `.`): `conv` / attention per layer, the LFM2
/// names (`q_layernorm`, `out_proj`) or LFM3's (`q_norm`, `o_proj`, a gate per head).
#[allow(clippy::too_many_arguments)]
fn stack(t: &mut Tensors, p: &str, conv: &[bool], h: usize, heads: usize, kv: usize, hd: usize, inter: usize, kernel: usize, lfm3: bool) {
    let w = |t: &mut Tensors, n: &str, o: usize, i: usize| t.add(n, &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    for (l, &c) in conv.iter().enumerate() {
        let lp = format!("{p}layers.{l}.");
        if c {
            w(t, &format!("{lp}conv.in_proj.weight"), 3 * h, h);
            w(t, &format!("{lp}conv.out_proj.weight"), h, h);
            t.add(&format!("{lp}conv.conv.weight"), &[h, 1, kernel], 0.5, 0.0);
        } else {
            let ap = format!("{lp}self_attn.");
            let (qn, kn, o) = if lfm3 {
                ("q_norm", "k_norm", "o_proj")
            } else {
                ("q_layernorm", "k_layernorm", "out_proj")
            };
            w(t, &format!("{ap}q_proj.weight"), heads * hd, h);
            w(t, &format!("{ap}k_proj.weight"), kv * hd, h);
            w(t, &format!("{ap}v_proj.weight"), kv * hd, h);
            w(t, &format!("{ap}{o}.weight"), h, heads * hd);
            t.add(&format!("{ap}{qn}.weight"), &[hd], 0.2, 1.0);
            t.add(&format!("{ap}{kn}.weight"), &[hd], 0.2, 1.0);
            if lfm3 {
                w(t, &format!("{ap}gate_proj.weight"), heads, h);
            }
        }
        t.add(&format!("{lp}operator_norm.weight"), &[h], 0.2, 1.0);
        t.add(&format!("{lp}ffn_norm.weight"), &[h], 0.2, 1.0);
        w(t, &format!("{lp}feed_forward.w1.weight"), inter, h);
        w(t, &format!("{lp}feed_forward.w3.weight"), inter, h);
        w(t, &format!("{lp}feed_forward.w2.weight"), h, inter);
    }
    t.add(&format!("{p}embedding_norm.weight"), &[h], 0.2, 1.0);
}

/// Writes the codec's decoder weights into [`write_config`]'s folder `dir`
/// (`audio_tokenizer/model.safetensors`, bf16) at the sizes its backbone has fixed in code
/// (eight LFM3 layers of 512, attention in layers 2, 4 and 6 with 8 heads of 64 over 2,
/// feed-forwards of 2304, 7-tap convolutions; about 75 MB) and the config's for the rest (4
/// quantizers of FSQ levels 8, 7, 6, 6 into 256, a 1280-point inverse STFT).
pub fn write_codec(dir: &Path) -> Result<()> {
    let (d, qd, eff, bins) = (512usize, 256usize, 16usize, 641usize);
    let mut t = Tensors::new(0x14);
    let conv: Vec<bool> = (0..8).map(|i| !matches!(i, 2 | 4 | 6)).collect();
    stack(&mut t, "decoder.lfm.", &conv, d, 8, 2, 64, 2304, 7, true);
    for l in 0..8 {
        for n in ["post_operator_norm", "post_ffn_norm"] {
            t.add(&format!("decoder.lfm.layers.{l}.{n}.weight"), &[d], 0.2, 1.0);
        }
    }
    t.linear("quantizer.project_out", qd, eff);
    t.linear("from_quantizer", d, qd);
    t.linear("decoder.lin", 2 * bins, d);
    let window: Vec<f32> = (0..1280)
        .map(|i| (std::f32::consts::PI * i as f32 / 1280.0).sin().powi(2))
        .collect();
    t.list.push(("decoder.istft.window".into(), vec![1280], window));
    crate::bagel::tiny::write_bf16(&dir.join(super::CODEC_DIR).join("model.safetensors"), &t.list)
}

/// Loads [`write_codec`]'s decoder on the CPU and decodes two frames of codes.
pub fn run_codec(dir: &Path) -> Result<()> {
    let cdir = dir.join(super::CODEC_DIR);
    let files = ModelFiles::open(&cdir, true)?;
    let c = super::codec::CodecDecoder::load(super::codec::CodecConfig::load(&cdir)?, &files)?;
    let codes: Vec<u32> = (0..8).map(|i| (i * 211 % 2016) as u32).collect();
    crate::gpu::on_cpu(|| c.decode(&codes, 2))?;
    Ok(())
}

/// Writes [`write_config`]'s folder `dir` with `model.safetensors` (bf16): the audio encoder and
/// its projector, the vision tower and its projector, and the speech head (the depth decoder
/// and the frames' embeddings), at the config's sizes.
pub fn write_parts(dir: &Path) -> Result<()> {
    write_config(dir)?;
    let th = 64;
    let mut t = Tensors::new(0x13);
    let lin = |t: &mut Tensors, p: &str, o: usize, i: usize| t.linear(p, o, i);
    // The audio encoder: 8 channels over 16 mel bins, width 32, a conv and an attention layer
    // (4 heads of 8 over 2), feed-forward of 64 (96 rounded as Lfm2MLP does).
    let (c, nm, ah) = (8, 16, 32);
    let a = "model.audio_encoder.";
    for n in ["conv_in", "conv_mid", "conv_end"] {
        t.add(&format!("{a}downsample.{n}.weight"), &[c, 1, 3, 3], 0.5, 0.0);
        t.add(&format!("{a}downsample.{n}.bias"), &[c], 0.1, 0.0);
    }
    for (n, o, i) in [("lin_mid", c, c), ("lin_end", c, c), ("lin_out", ah, nm / 8 * c)] {
        t.add(&format!("{a}downsample.{n}.weight"), &[o, i, 1, 1], 2.0 / (i as f32).sqrt(), 0.0);
        t.add(&format!("{a}downsample.{n}.bias"), &[o], 0.1, 0.0);
    }
    stack(&mut t, &format!("{a}lfm."), &[true, false], ah, 4, 2, 8, 64, 3, false);
    t.add("model.audio_projector.layer_norm.weight", &[ah], 0.2, 1.0);
    t.add("model.audio_projector.layer_norm.bias", &[ah], 0.1, 0.0);
    lin(&mut t, "model.audio_projector.linear_1", th, ah);
    lin(&mut t, "model.audio_projector.linear_2", th, th);
    // The vision tower: width 32, a conv and an attention layer, patches of 3 x 2 x 4 x 4
    // values, merged 2 x 2 into the projector's 48.
    let (vh, mm, ph) = (32, 4, 48);
    let v = "model.vision_tower.";
    for (l, conv) in [true, false].into_iter().enumerate() {
        let lp = format!("{v}layers.{l}.");
        if conv {
            lin(&mut t, &format!("{lp}conv.in_proj"), 3 * vh, vh);
            lin(&mut t, &format!("{lp}conv.out_proj"), vh, vh);
            t.add(&format!("{lp}conv.spatial_conv.weight"), &[vh, 1, 3, 3], 0.3, 0.0);
        } else {
            let ap = format!("{lp}self_attn.");
            lin(&mut t, &format!("{ap}q_proj"), vh, vh);
            lin(&mut t, &format!("{ap}k_proj"), 2 * 8, vh);
            lin(&mut t, &format!("{ap}v_proj"), 2 * 8, vh);
            lin(&mut t, &format!("{ap}out_proj"), vh, vh);
            t.add(&format!("{ap}q_layernorm.weight"), &[8], 0.2, 1.0);
            t.add(&format!("{ap}k_layernorm.weight"), &[8], 0.2, 1.0);
        }
        t.add(&format!("{lp}operator_norm.weight"), &[vh], 0.2, 1.0);
        t.add(&format!("{lp}ffn_norm.weight"), &[vh], 0.2, 1.0);
        lin(&mut t, &format!("{lp}feed_forward.w1"), 48, vh);
        lin(&mut t, &format!("{lp}feed_forward.w3"), 48, vh);
        lin(&mut t, &format!("{lp}feed_forward.w2"), vh, 48);
    }
    lin(&mut t, &format!("{v}patchifier"), vh, 3 * 2 * 4 * 4);
    t.add(&format!("{v}embedding_norm.weight"), &[vh], 0.2, 1.0);
    t.add("model.multi_modal_projector.layer_norm.weight", &[vh], 0.2, 1.0);
    t.add("model.multi_modal_projector.layer_norm.bias", &[vh], 0.1, 0.0);
    lin(&mut t, "model.multi_modal_projector.linear_1", ph, vh * mm);
    lin(&mut t, "model.multi_modal_projector.linear_2", th, ph);
    // The speech head: 4 codebooks of 17, a depth decoder 32 wide (2 attention layers, 4 heads
    // of 8 over 2, feed-forward of 48, no sandwich norms).
    let (dh, nq, cs) = (32, 4, 17);
    let d = "model.depth_decoder.";
    t.add(&format!("{d}mask_embedding"), &[dh], 0.5, 0.0);
    for i in 0..nq {
        t.add(&format!("{d}depth_embeddings.{i}.embedding.weight"), &[cs, dh], 0.5, 0.0);
        t.add(&format!("{d}depth_embeddings.{i}.embedding_norm.weight"), &[dh], 0.2, 1.0);
    }
    t.add("model.codebook_embedding.weight", &[nq * cs, th], 0.5, 0.0);
    lin(&mut t, &format!("{d}depth_linear"), nq * dh, th);
    stack(&mut t, &format!("{d}model."), &[false, false], dh, 4, 2, 8, 48, 7, true);
    crate::bagel::tiny::write_bf16(&dir.join("model.safetensors"), &t.list)
}

/// Loads [`write_parts`]'s folder `dir` on the CPU and runs each part once: the audio encoder
/// on half a second of a tone, the vision tower on a 4 x 4 grid of patches, the speech head on
/// one frame.
pub fn run_parts(dir: &Path) -> Result<()> {
    run_config(dir)?;
    let c = OmniConfig::load(dir)?;
    let files = ModelFiles::open(dir, true)?;
    let th = c.text_hidden;
    crate::gpu::on_cpu(|| -> Result<()> {
        let enc = super::audio::AudioEncoder::load(EncoderConfig::from_json(&c.raw["audio_encoder_config"])?, &files, th)?;
        let fc = super::audio::FeatureConfig::load(dir)?;
        let fc = super::audio::FeatureConfig {
            n_mels: enc.cfg.n_mels,
            ..fc
        };
        let pcm: Vec<f32> = (0..8000).map(|i| 0.3 * (i as f32 * 0.07).sin()).collect();
        let mel = super::audio::log_mel(&pcm, &fc);
        enc.encode(&mel, mel.len() / fc.n_mels);
        let vc = VisionConfig::from_json(&c.raw)?;
        let (side, pd) = (2 * vc.merge, vc.patch_dim);
        let tower = super::vision::VisionTower::load(vc, &files, th)?;
        let px = crate::qwen_vision::Pixels {
            data: (0..side * side * pd).map(|i| (i % 11) as f32 * 0.1 - 0.5).collect(),
            grid: (1, side, side),
        };
        tower.encode(&px);
        let speech = super::Speech::load(c.clone(), &files)?;
        let hidden: Vec<f32> = (0..th).map(|i| (i % 7) as f32 * 0.1).collect();
        let opts = super::SpeechOptions::load(dir);
        let codes = speech.sample_frame(&hidden, &[], &opts, &mut super::Rng::new(1));
        speech.frame_embedding(&codes);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    /// The codec's decoder at its fixed sizes loads and decodes.
    #[test]
    fn tiny_codec_decodes() {
        let dir = crate::testdir::path("lfm3-omni-codec");
        super::write_config(&dir).unwrap();
        super::write_codec(&dir).unwrap();
        super::run_codec(&dir).unwrap();
    }
}
