//! A tiny random FLUX.2 \[klein\] pipeline folder, for end-to-end tests of code that loads one
//! (the pipeline's own tests, the server's image routes) without the 16 GB release.
//!
//! [`write_tiny_release`] writes a diffusers `Flux2KleinPipeline` folder with every component
//! the loader reads: a Qwen3 text encoder of 28 layers of 32 wide (the pipeline reads the
//! residual stream after layers 9, 18 and 27) with a byte-level tokenizer holding Qwen's special
//! tokens, a FLUX.2 transformer (2 double and 2 single blocks of 64 wide, 16 latent channels,
//! text width 96), an `AutoencoderKLFlux2` (4 latent channels, encoder, decoder, `quant_conv` /
//! `post_quant_conv` and the batch-norm statistics) and the flow-matching scheduler.
//! [`write_tiny_transformer`] writes the transformer alone, in diffusers' or in Black Forest
//! Labs' tensor names (the same weights). The weights are deterministic uniform noise (f32),
//! scaled so activations stay finite; the images are noise too. About 3 MB.

use crate::sd3::tiny::{St, write_json};
use anyhow::{Context, Result};
use serde_json::json;
use std::path::Path;

/// Transformer: 2 heads of 32 (hidden 64; four rotary axes of 8).
const HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const DOUBLES: usize = 2;
const SINGLES: usize = 2;
/// The text encoder: width, layers (one more than the last the pipeline reads), heads.
const TEXT_H: usize = 32;
const TEXT_LAYERS: usize = 28;
const TEXT_HEADS: usize = 2;
const TEXT_HEAD_DIM: usize = 16;
const TEXT_INTER: usize = 64;
/// VAE latent channels (a latent token is a 2 x 2 patch of them) and block width.
const LATENT: usize = 4;
const VAE_CH: usize = 32;
const VAE_LEVELS: usize = 4;

/// The tokenizer's special tokens, from id 256 (the bytes come first).
const SPECIAL: [&str; 5] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"];

fn text_encoder(dir: &Path, seed: u64) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let (h, heads, kv, hd, inter) = (TEXT_H, TEXT_HEADS, 1, TEXT_HEAD_DIM, TEXT_INTER);
    let vocab = 256 + SPECIAL.len();
    write_json(
        &dir.join("config.json"),
        &json!({
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
            "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": TEXT_LAYERS,
            "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "vocab_size": vocab,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "hidden_act": "silu", "attention_bias": false,
            "max_position_embeddings": 4096, "tie_word_embeddings": true, "eos_token_id": 258,
        }),
    )?;
    let mut st = St::new(seed);
    st.add("model.embed_tokens.weight", &[vocab, h], 0.6, 0.0);
    st.norm("model.norm", h, false);
    for l in 0..TEXT_LAYERS {
        let p = format!("model.layers.{l}");
        for (n, o, i) in [
            ("self_attn.q_proj", heads * hd, h),
            ("self_attn.k_proj", kv * hd, h),
            ("self_attn.v_proj", kv * hd, h),
            ("self_attn.o_proj", h, heads * hd),
            ("mlp.gate_proj", inter, h),
            ("mlp.up_proj", inter, h),
            ("mlp.down_proj", h, inter),
        ] {
            st.linear(&format!("{p}.{n}"), o, i, 0.6, false);
        }
        for n in ["self_attn.q_norm", "self_attn.k_norm"] {
            st.norm(&format!("{p}.{n}"), hd, false);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            st.norm(&format!("{p}.{n}"), h, false);
        }
    }
    st.write(&dir.join("model.safetensors"))
}

/// The transformer's tensors under diffusers' names.
fn transformer_tensors(seed: u64, guidance: bool) -> St {
    let d = HEADS * HEAD_DIM;
    let (inner, joint, c) = (3 * d, 3 * TEXT_H, 4 * LATENT);
    let mut st = St::new(seed);
    st.linear("x_embedder", d, c, 1.0, false);
    st.linear("context_embedder", d, joint, 1.0, false);
    let mut embedders = vec!["timestep_embedder"];
    if guidance {
        embedders.push("guidance_embedder");
    }
    for e in embedders {
        st.linear(&format!("time_guidance_embed.{e}.linear_1"), d, 256, 1.0, false);
        st.linear(&format!("time_guidance_embed.{e}.linear_2"), d, d, 1.0, false);
    }
    st.linear("double_stream_modulation_img.linear", 6 * d, d, 0.3, false);
    st.linear("double_stream_modulation_txt.linear", 6 * d, d, 0.3, false);
    st.linear("single_stream_modulation.linear", 3 * d, d, 0.3, false);
    for i in 0..DOUBLES {
        let p = format!("transformer_blocks.{i}");
        for n in [
            "to_q",
            "to_k",
            "to_v",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_out.0",
            "to_add_out",
        ] {
            st.linear(&format!("{p}.attn.{n}"), d, d, 1.0, false);
        }
        for n in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"] {
            st.norm(&format!("{p}.attn.{n}"), HEAD_DIM, false);
        }
        for ff in ["ff", "ff_context"] {
            st.linear(&format!("{p}.{ff}.linear_in"), 2 * inner, d, 1.0, false);
            st.linear(&format!("{p}.{ff}.linear_out"), d, inner, 0.5, false);
        }
    }
    for i in 0..SINGLES {
        let p = format!("single_transformer_blocks.{i}.attn");
        st.linear(&format!("{p}.to_qkv_mlp_proj"), 3 * d + 2 * inner, d, 1.0, false);
        st.linear(&format!("{p}.to_out"), d, d + inner, 0.5, false);
        st.norm(&format!("{p}.norm_q"), HEAD_DIM, false);
        st.norm(&format!("{p}.norm_k"), HEAD_DIM, false);
    }
    st.linear("norm_out.linear", 2 * d, d, 0.3, false);
    st.linear("proj_out", c, d, 1.0, false);
    st
}

/// `st` (diffusers names) under Black Forest Labs' names: q / k / v of the double blocks fused
/// by rows, the output modulation's halves swapped ((scale, shift) to (shift, scale)), norm
/// weights as `scale`.
fn to_bfl(st: St) -> St {
    let d = HEADS * HEAD_DIM;
    let mut out = St::new(0);
    let mut fused: std::collections::BTreeMap<String, [Vec<f32>; 3]> = Default::default();
    for (name, shape, v) in st.tensors {
        let top = [
            ("x_embedder.", "img_in."),
            ("context_embedder.", "txt_in."),
            ("time_guidance_embed.timestep_embedder.linear_1.", "time_in.in_layer."),
            ("time_guidance_embed.timestep_embedder.linear_2.", "time_in.out_layer."),
            ("time_guidance_embed.guidance_embedder.linear_1.", "guidance_in.in_layer."),
            ("time_guidance_embed.guidance_embedder.linear_2.", "guidance_in.out_layer."),
            ("double_stream_modulation_img.linear.", "double_stream_modulation_img.lin."),
            ("double_stream_modulation_txt.linear.", "double_stream_modulation_txt.lin."),
            ("single_stream_modulation.linear.", "single_stream_modulation.lin."),
            ("proj_out.", "final_layer.linear."),
        ];
        if let Some((_, b)) = top.iter().find(|(a, _)| name.starts_with(a)) {
            out.tensors.push((format!("{b}weight"), shape, v));
        } else if name == "norm_out.linear.weight" {
            let (scale, shift) = v.split_at(d * d);
            out.tensors
                .push(("final_layer.adaLN_modulation.1.weight".into(), shape, [shift, scale].concat()));
        } else if let Some((i, tail)) = name.strip_prefix("transformer_blocks.").and_then(|r| r.split_once('.')) {
            let p = format!("double_blocks.{i}");
            let qkv = [
                ("attn.to_q.weight", "img_attn.qkv", 0),
                ("attn.to_k.weight", "img_attn.qkv", 1),
                ("attn.to_v.weight", "img_attn.qkv", 2),
                ("attn.add_q_proj.weight", "txt_attn.qkv", 0),
                ("attn.add_k_proj.weight", "txt_attn.qkv", 1),
                ("attn.add_v_proj.weight", "txt_attn.qkv", 2),
            ];
            if let Some((_, b, k)) = qkv.iter().find(|(a, _, _)| *a == tail) {
                fused.entry(format!("{p}.{b}.weight")).or_default()[*k] = v;
                continue;
            }
            let b = match tail {
                "attn.norm_q.weight" => "img_attn.norm.query_norm.scale",
                "attn.norm_k.weight" => "img_attn.norm.key_norm.scale",
                "attn.norm_added_q.weight" => "txt_attn.norm.query_norm.scale",
                "attn.norm_added_k.weight" => "txt_attn.norm.key_norm.scale",
                "attn.to_out.0.weight" => "img_attn.proj.weight",
                "attn.to_add_out.weight" => "txt_attn.proj.weight",
                "ff.linear_in.weight" => "img_mlp.0.weight",
                "ff.linear_out.weight" => "img_mlp.2.weight",
                "ff_context.linear_in.weight" => "txt_mlp.0.weight",
                "ff_context.linear_out.weight" => "txt_mlp.2.weight",
                t => panic!("unexpected tensor {t}"),
            };
            out.tensors.push((format!("{p}.{b}"), shape, v));
        } else if let Some((i, tail)) = name.strip_prefix("single_transformer_blocks.").and_then(|r| r.split_once('.')) {
            let b = match tail {
                "attn.to_qkv_mlp_proj.weight" => "linear1.weight",
                "attn.to_out.weight" => "linear2.weight",
                "attn.norm_q.weight" => "norm.query_norm.scale",
                "attn.norm_k.weight" => "norm.key_norm.scale",
                t => panic!("unexpected tensor {t}"),
            };
            out.tensors.push((format!("single_blocks.{i}.{b}"), shape, v));
        } else {
            panic!("unexpected tensor {name}");
        }
    }
    for (name, parts) in fused {
        out.tensors.push((name, vec![3 * d, d], parts.concat()));
    }
    out
}

/// Writes the tiny transformer alone to the file `path`: diffusers' names, or (`bfl`) the same
/// weights under Black Forest Labs' (the layout of `flux-2-klein-4b.safetensors`); with
/// `guidance`, a model with a guidance embedder (FLUX.2 \[dev\]'s kind).
pub fn write_tiny_transformer(path: &Path, bfl: bool, guidance: bool) -> Result<()> {
    let st = transformer_tensors(0xf2_0002, guidance);
    if bfl { to_bfl(st) } else { st }.write(path)
}

fn transformer(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    write_json(
        &dir.join("config.json"),
        &json!({
            "_class_name": "Flux2Transformer2DModel",
            "attention_head_dim": HEAD_DIM, "axes_dims_rope": [8, 8, 8, 8], "eps": 1e-6, "guidance_embeds": false,
            "in_channels": 4 * LATENT, "joint_attention_dim": 3 * TEXT_H, "mlp_ratio": 3.0,
            "num_attention_heads": HEADS, "num_layers": DOUBLES, "num_single_layers": SINGLES,
            "out_channels": null, "patch_size": 1, "rope_theta": 2000, "timestep_guidance_channels": 256,
        }),
    )?;
    write_tiny_transformer(&dir.join("diffusion_pytorch_model.safetensors"), false, false)
}

/// The `AutoencoderKLFlux2`: `VAE_CH` channels at every level, one resnet per encoder level
/// (two per decoder level), 1 x 1 `quant_conv` / `post_quant_conv`, batch-norm statistics over
/// the patchified latent.
fn vae(dir: &Path, seed: u64) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let c = VAE_CH;
    write_json(
        &dir.join("config.json"),
        &json!({
            "_class_name": "AutoencoderKLFlux2",
            "in_channels": 3, "out_channels": 3, "latent_channels": LATENT,
            "block_out_channels": vec![c; VAE_LEVELS],
            "down_block_types": vec!["DownEncoderBlock2D"; VAE_LEVELS],
            "up_block_types": vec!["UpDecoderBlock2D"; VAE_LEVELS],
            "layers_per_block": 1, "norm_num_groups": 32, "act_fn": "silu", "sample_size": 64,
            "patch_size": [2, 2], "batch_norm_eps": 1e-4, "batch_norm_momentum": 0.1,
            "use_quant_conv": true, "use_post_quant_conv": true, "mid_block_add_attention": true, "force_upcast": true,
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
    for (n, w) in [("quant_conv", 2 * LATENT), ("post_quant_conv", LATENT)] {
        st.add(&format!("{n}.weight"), &[w, w, 1, 1], (3.0 / w as f32).sqrt(), 0.0);
        st.add(&format!("{n}.bias"), &[w], 0.02, 0.0);
    }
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
    st.add("bn.running_mean", &[4 * LATENT], 0.2, 0.0);
    st.add("bn.running_var", &[4 * LATENT], 0.3, 1.0);
    st.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Writes a tiny random FLUX.2 \[klein\] diffusers folder to `dir` (created if needed): what
/// [`super::Pipeline::load`] reads. `distilled` is `model_index.json`'s `is_distilled` (true:
/// the step-distilled kind, as `FLUX.2-klein-4B`; false: a base model, with guidance). The
/// contents depend on nothing but this code.
pub fn write_tiny_release(dir: &Path, distilled: bool) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    write_json(
        &dir.join("model_index.json"),
        &json!({
            "_class_name": "Flux2KleinPipeline",
            "_diffusers_version": "0.37.0.dev0",
            "_name_or_path": "oxinfer/flux2-klein-tiny-random",
            "is_distilled": distilled,
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "Qwen3ForCausalLM"],
            "tokenizer": ["transformers", "Qwen2TokenizerFast"],
            "transformer": ["diffusers", "Flux2Transformer2DModel"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
        }),
    )?;
    let sched = dir.join("scheduler");
    std::fs::create_dir_all(&sched)?;
    write_json(
        &sched.join("scheduler_config.json"),
        &json!({
            "_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000, "shift": 3.0,
            "use_dynamic_shifting": true, "time_shift_type": "exponential", "base_shift": 0.5, "max_shift": 1.15,
            "base_image_seq_len": 256, "max_image_seq_len": 4096,
        }),
    )?;
    let tok = dir.join("tokenizer");
    std::fs::create_dir_all(&tok)?;
    write_json(&tok.join("tokenizer.json"), &crate::inkling::tiny::byte_tokenizer(&SPECIAL, 256))?;
    text_encoder(&dir.join("text_encoder"), 0xf2_0001)?;
    transformer(&dir.join("transformer"))?;
    vae(&dir.join("vae"), 0xf2_0003)
}
