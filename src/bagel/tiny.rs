//! A tiny random BAGEL language model and SigLIP tower (uniform noise from a fixed-seed
//! generator: deterministic, meaningless) for the tests of the loaders without a released
//! checkpoint: [`write`] writes `llm_config.json`, `vit_config.json` and their weights,
//! [`run`] loads both on the CPU, encodes a picture and runs it and a few tokens through the
//! decoder.

use super::llm::{Block, Ctx, Llm, LlmConfig};
use super::siglip::{Vit, VitConfig};
use crate::flux::tiny::Tensors;
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Positions per side of the tiny tower's position grids.
const GRID: usize = 4;

/// Writes into the folder `dir`: a two-layer Qwen2 decoder of width 32 (4 heads over 2 KV
/// heads) with its understanding expert and head, a two-layer SigLIP tower of width 24 (two
/// heads, 2-pixel patches) and the connector.
pub fn write(dir: &Path) -> Result<()> {
    let (h, inter, layers, nh, nkv, vocab) = (32, 48, 2, 4, 2, 64);
    let hd = h / nh;
    let (vd, vinter, vlayers, vheads, p) = (24, 40, 2, 2, 2);
    let llm = json!({
        "model_type": "qwen2", "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": layers,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "vocab_size": vocab, "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
    });
    // (num_hidden_layers counts the layer BAGEL drops.)
    let vit = json!({
        "hidden_size": vd, "intermediate_size": vinter, "num_hidden_layers": vlayers + 1,
        "num_attention_heads": vheads, "patch_size": p, "layer_norm_eps": 1e-6,
    });
    let mut t = Tensors::new(0xba);
    let w = |t: &mut Tensors, n: &str, o: usize, i: usize| t.add(&format!("{n}.weight"), &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    let norm = |t: &mut Tensors, n: &str, c: usize| t.add(&format!("{n}.weight"), &[c], 0.2, 1.0);
    t.add("language_model.model.embed_tokens.weight", &[vocab, h], 0.6, 0.0);
    norm(&mut t, "language_model.model.norm", h);
    w(&mut t, "language_model.lm_head", vocab, h);
    for i in 0..layers {
        let p = format!("language_model.model.layers.{i}");
        norm(&mut t, &format!("{p}.input_layernorm"), h);
        norm(&mut t, &format!("{p}.post_attention_layernorm"), h);
        for (n, o) in [("q_proj", nh * hd), ("k_proj", nkv * hd), ("v_proj", nkv * hd)] {
            t.linear(&format!("{p}.self_attn.{n}"), o, h);
        }
        w(&mut t, &format!("{p}.self_attn.o_proj"), h, nh * hd);
        norm(&mut t, &format!("{p}.self_attn.q_norm"), hd);
        norm(&mut t, &format!("{p}.self_attn.k_norm"), hd);
        w(&mut t, &format!("{p}.mlp.gate_proj"), inter, h);
        w(&mut t, &format!("{p}.mlp.up_proj"), inter, h);
        w(&mut t, &format!("{p}.mlp.down_proj"), h, inter);
    }
    let pre = "vit_model.vision_model";
    for i in 0..vlayers {
        let l = format!("{pre}.encoder.layers.{i}");
        for n in ["layer_norm1", "layer_norm2"] {
            t.add(&format!("{l}.{n}.weight"), &[vd], 0.2, 1.0);
            t.add(&format!("{l}.{n}.bias"), &[vd], 0.1, 0.0);
        }
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            t.linear(&format!("{l}.self_attn.{n}"), vd, vd);
        }
        t.linear(&format!("{l}.mlp.fc1"), vinter, vd);
        t.linear(&format!("{l}.mlp.fc2"), vd, vinter);
    }
    t.add(&format!("{pre}.embeddings.position_embedding.weight"), &[GRID * GRID, vd], 0.2, 0.0);
    t.linear(&format!("{pre}.embeddings.patch_embedding"), vd, 3 * p * p);
    t.add(&format!("{pre}.post_layernorm.weight"), &[vd], 0.2, 1.0);
    t.add(&format!("{pre}.post_layernorm.bias"), &[vd], 0.1, 0.0);
    t.linear("connector.fc1", h, vd);
    t.linear("connector.fc2", h, h);
    t.add("vit_pos_embed.pos_embed", &[GRID * GRID, h], 0.2, 0.0);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("llm_config.json"), llm.to_string())?;
    std::fs::write(dir.join("vit_config.json"), vit.to_string())?;
    // (`vit_pos_embed` is read as bf16 rows: the file is bf16 throughout.)
    let list: Vec<_> = t.list.iter().map(|(n, s, v)| (n.clone(), s.clone(), v.clone())).collect();
    write_bf16(&dir.join("model.safetensors"), &list)
}

/// `tensors` as one bf16 safetensors file.
pub(crate) fn write_bf16(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, vals) in tensors {
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        header.insert(
            name.clone(),
            json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut head = serde_json::Value::Object(header).to_string().into_bytes();
    while !head.len().is_multiple_of(8) {
        head.push(b' ');
    }
    let mut out = (head.len() as u64).to_le_bytes().to_vec();
    out.extend(head);
    out.extend(data);
    std::fs::write(path, out)?;
    Ok(())
}

/// Loads [`write`]'s folder `dir` on the CPU as the pipeline reads it (the configs, the
/// position grid's side from its weights), encodes a 4 x 6 picture and runs its embeddings and
/// three text tokens through the decoder and the head.
pub fn run(dir: &Path) -> Result<()> {
    let read = |n: &str| crate::config::parse_config(&crate::fsx::read(&dir.join(n))?);
    let lcfg = LlmConfig::from_json(&read("llm_config.json")?)?;
    let files = ModelFiles::open(dir, true)?;
    let h = lcfg.hidden_size;
    let llm = Llm::load(lcfg, &files, Quant::Bf16, false, true)?;
    let vit = Vit::load(VitConfig::from_json(&read("vit_config.json")?, GRID), &files, h, Quant::Bf16)?;
    let p = vit.cfg.patch;
    let (ph, pw) = (2 * p, 3 * p);
    let px: Vec<f32> = (0..ph * pw * 3).map(|i| (i % 11) as f32 / 5.5 - 1.0).collect();
    crate::gpu::on_cpu(|| -> Result<()> {
        let img = vit.encode(&px, ph, pw, None)?;
        let mut kv = llm.new_kv();
        let text = llm.embed(&[1, 2, 3]);
        llm.forward(
            Ctx::Append(&mut kv),
            Block {
                und: text,
                gen_: Vec::new(),
                pos: 0,
                text: true,
            },
        )?;
        let (x, _) = llm.forward(
            Ctx::Append(&mut kv),
            Block {
                und: img,
                gen_: Vec::new(),
                pos: 3,
                text: false,
            },
        )?;
        llm.logits(&x, x.len() / h)?;
        Ok(())
    })
}
