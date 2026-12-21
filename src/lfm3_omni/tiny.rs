//! The configuration of a tiny LFM3-Omni (the released `config.json`'s keys, small sizes) for
//! the tests of the parsers without a released checkpoint: [`write_config`] writes it,
//! [`run_config`] reads it as the model's loaders do (the model, the depth decoder, the audio
//! encoder and the vision tower's settings).

use super::OmniConfig;
use super::audio::EncoderConfig;
use super::vision::VisionConfig;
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
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    Ok(())
}

/// Reads [`write_config`]'s folder `dir` as the loaders do.
pub fn run_config(dir: &Path) -> Result<()> {
    let c = OmniConfig::load(dir)?;
    EncoderConfig::from_json(&c.raw["audio_encoder_config"])?;
    VisionConfig::from_json(&c.raw)?;
    Ok(())
}
