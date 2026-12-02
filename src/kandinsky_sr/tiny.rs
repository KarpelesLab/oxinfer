//! A tiny random Kandinsky ImageSR bundle, for end-to-end tests of code that loads one (the
//! pipeline's own tests, the server's image routes) without the 8 GB release.
//!
//! [`write_tiny_release`] writes a `KandinskyImageSRPipeline` folder with what the loader
//! reads: a baked ImageSR transformer (2 blocks of 64 wide in 2 heads, rotary axes 8 / 12 / 12,
//! 4 latent channels, an 8 x 8 latent tile, tables for the release's 26 timesteps) and an
//! `AutoencoderKL` laid out as FLUX.1's (4 latent channels, 4 levels of 32, no quant convs).
//! A tile is 64 pixels. The weights are deterministic uniform noise (f32), scaled so
//! activations stay finite; the images are noise too. About 1.5 MB.

use crate::sd3::tiny::{St, write_json};
use anyhow::{Context, Result};
use serde_json::json;
use std::path::Path;

const HEADS: usize = 2;
const AXES: [usize; 3] = [8, 12, 12];
const BLOCKS: usize = 2;
const FF: usize = 128;
const TIME: usize = 16;
/// VAE latent channels and block width.
const LATENT: usize = 4;
const VAE_CH: usize = 32;
const VAE_LEVELS: usize = 4;
/// The side of the latent tile (a tile is 64 pixels).
pub const LATENT_TILE: usize = 8;

/// The timesteps of the released bundle's tables.
pub const TIMESTEPS: [f64; 26] = [
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244,
    0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
];

fn transformer(dir: &Path, seed: u64, baked_modulation: bool) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let hd: usize = AXES.iter().sum();
    let (d, t) = (HEADS * hd, TIMESTEPS.len());
    write_json(
        &dir.join("config.json"),
        &json!({
            "_class_name": "KandinskyImageSRBakedTransformer3DModel", "_diffusers_version": "0.41.0",
            "attention_type": "regular", "axes_dims": AXES, "baked_latent_size": LATENT_TILE, "baked_timesteps": TIMESTEPS,
            "ff_dim": FF, "in_visual_dim": LATENT, "model_dim": d, "num_visual_blocks": BLOCKS, "out_visual_dim": LATENT,
            "patch_size": [1, 2, 2], "time_dim": TIME, "visual_cond": false, "baked_visual_modulation": baked_modulation,
        }),
    )?;
    let mut st = St::new(seed);
    st.linear("visual_embeddings.in_layer", d, 4 * LATENT, 1.0, true);
    st.add("time_embed_table", &[t, TIME], 1.0, 0.0);
    for i in 0..BLOCKS {
        let p = format!("visual_transformer_blocks.{i}");
        for n in ["to_query", "to_key", "to_value", "out_layer"] {
            st.linear(&format!("{p}.self_attention.{n}"), d, d, 1.0, true);
        }
        for n in ["query_norm", "key_norm"] {
            st.norm(&format!("{p}.self_attention.{n}"), hd, false);
        }
        st.linear(&format!("{p}.feed_forward.in_layer"), FF, d, 1.0, false);
        st.linear(&format!("{p}.feed_forward.out_layer"), d, FF, 1.0, false);
        if baked_modulation {
            st.add(&format!("{p}.visual_modulation_table"), &[t, 6 * d], 0.3, 0.0);
        } else {
            st.linear(&format!("{p}.visual_modulation.out_layer"), 9 * d, TIME, 0.3, true);
        }
        st.add(&format!("{p}.xattn_bias_table"), &[t, d], 0.1, 0.0);
    }
    st.linear("out_layer.modulation.out_layer", 2 * d, TIME, 0.3, true);
    st.linear("out_layer.out_layer", 4 * LATENT, d, 1.0, true);
    st.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

fn vae(dir: &Path, seed: u64) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let c = VAE_CH;
    write_json(
        &dir.join("config.json"),
        &json!({
            "_class_name": "AutoencoderKL", "_diffusers_version": "0.41.0",
            "in_channels": 3, "out_channels": 3, "latent_channels": LATENT,
            "block_out_channels": vec![c; VAE_LEVELS],
            "down_block_types": vec!["DownEncoderBlock2D"; VAE_LEVELS],
            "up_block_types": vec!["UpDecoderBlock2D"; VAE_LEVELS],
            "layers_per_block": 1, "norm_num_groups": 32, "act_fn": "silu", "sample_size": 64,
            "scaling_factor": 0.3611, "shift_factor": 0.1159, "latents_mean": null, "latents_std": null,
            "use_quant_conv": false, "use_post_quant_conv": false, "mid_block_add_attention": true, "force_upcast": true,
        }),
    )?;
    let mut st = St::new(seed);
    let resnet = |st: &mut St, p: &str| {
        st.norm(&format!("{p}.norm1"), c, true);
        st.conv(&format!("{p}.conv1"), c, c, 1.0);
        st.norm(&format!("{p}.norm2"), c, true);
        st.conv(&format!("{p}.conv2"), c, c, 0.5);
    };
    let mid = |st: &mut St, p: &str| {
        resnet(st, &format!("{p}.mid_block.resnets.0"));
        let a = format!("{p}.mid_block.attentions.0");
        st.norm(&format!("{a}.group_norm"), c, true);
        for n in ["to_q", "to_k", "to_v", "to_out.0"] {
            st.linear(&format!("{a}.{n}"), c, c, 1.0, true);
        }
        resnet(st, &format!("{p}.mid_block.resnets.1"));
        st.norm(&format!("{p}.conv_norm_out"), c, true);
    };
    st.conv("encoder.conv_in", c, 3, 1.0);
    for i in 0..VAE_LEVELS {
        resnet(&mut st, &format!("encoder.down_blocks.{i}.resnets.0"));
        if i + 1 < VAE_LEVELS {
            st.conv(&format!("encoder.down_blocks.{i}.downsamplers.0.conv"), c, c, 1.0);
        }
    }
    mid(&mut st, "encoder");
    st.conv("encoder.conv_out", 2 * LATENT, c, 0.5);
    st.conv("decoder.conv_in", c, LATENT, 1.0);
    mid(&mut st, "decoder");
    for i in 0..VAE_LEVELS {
        for r in 0..2 {
            resnet(&mut st, &format!("decoder.up_blocks.{i}.resnets.{r}"));
        }
        if i + 1 < VAE_LEVELS {
            st.conv(&format!("decoder.up_blocks.{i}.upsamplers.0.conv"), c, c, 1.0);
        }
    }
    st.conv("decoder.conv_out", 3, c, 0.5);
    st.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Writes a tiny random Kandinsky ImageSR bundle to `dir` (created if needed): what
/// [`super::Pipeline::load`] reads. `baked_modulation` is the transformer's
/// `baked_visual_modulation` (true: the blocks' modulation as tables, as the release; false: as
/// a layer over the timestep embedding). The contents depend on nothing but this code.
pub fn write_tiny_release(dir: &Path, baked_modulation: bool) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    write_json(
        &dir.join("model_index.json"),
        &json!({
            "_class_name": "KandinskyImageSRPipeline",
            "_diffusers_version": "0.41.0",
            "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "upscale_factors": [1, 2, 4],
            "one_step_t_by_factor": {"1": 0.05, "2": 0.15, "4": 0.244},
            "tile_size": 8 * LATENT_TILE,
            "overlap": 0.25,
            "text_sequence_length": 4,
            "scale_factor": [1.0, 1.0, 1.0],
        }),
    )?;
    transformer(&dir.join("transformer"), 0x5a_0001, baked_modulation)?;
    vae(&dir.join("vae"), 0x5a_0002)
}
