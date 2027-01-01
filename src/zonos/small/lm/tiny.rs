//! Small GGUF with the same row vocabulary, mixer pattern, and block
//! boundaries as the released checkpoint. Exercises Q4_0 experts and
//! Q8_0 projections without downloading weights.

use super::{AUDIO, BOOKS, Gg, Lm, State, TEXT};
use crate::deepseek4::tiny::{Meta, gguf_bytes_as};
use crate::ggml::GgmlType;
use anyhow::Result;
use std::path::Path;

pub(crate) fn write(path: &Path, tokenizer_json: &str) -> Result<()> {
    let mut t = crate::flux::tiny::Tensors::new(37);
    let d = 32;
    let mut mat = |n: &str, s: &[usize]| t.add(n, s, 1. / (*s.last().unwrap() as f32).sqrt(), 0.);
    for i in 0..2 {
        mat(&format!("audio_embd.{i}.weight"), &[AUDIO, d]);
    }
    mat("text_embd.weight", &[TEXT + 1, d]);
    mat("output.weight", &[BOOKS * AUDIO, d]);
    mat("output_text.weight", &[TEXT, d]);
    mat("attnres_q.weight", &[17, d]);
    for i in 0..8 {
        let mut add = |n: &str, s: &[usize]| mat(&format!("blk.{i}.{n}"), s);
        if i % 4 == 3 {
            add("attn_in.weight", &[68, d]);
            add("attn_temp", &[4]);
        } else {
            add("gdn_in.weight", &[104, d]);
            add("gdn_conv.weight", &[64, 4]);
            add("gdn_A_log", &[4]);
            add("gdn_dt_bias", &[4]);
        }
        add("attn_output.weight", &[d, d]);
        if i == 0 {
            add("ffn_gate.weight", &[64, d]);
            add("ffn_up.weight", &[64, d]);
            add("ffn_down.weight", &[d, 64]);
        } else {
            add("ffn_gate_exps.weight", &[4, d, d]);
            add("ffn_up_exps.weight", &[4, d, d]);
            add("ffn_down_exps.weight", &[4, d, d]);
            add("ffn_latent_down.weight", &[d, d]);
            add("ffn_latent_up.weight", &[d, d]);
            add("router.weight", &[4, d]);
            add("router_bias", &[4]);
        }
    }
    for i in 0..8 {
        for n in ["attn_norm", "ffn_norm"] {
            t.add(&format!("blk.{i}.{n}.weight"), &[d], 0.25, 1.);
        }
        if i % 4 != 3 {
            t.add(&format!("blk.{i}.gdn_norm.weight"), &[8], 0.25, 1.);
        }
    }
    t.add("output_norm.weight", &[d], 0.25, 1.);
    let mut meta = vec![
        ("general.architecture", Meta::Str("zonos3_small")),
        (
            "zonos3_small.tokenizer.json",
            Meta::Str(Box::leak(tokenizer_json.to_owned().into_boxed_str())),
        ),
        ("zonos3_small.attention.pattern", Meta::Str("gdn3_global1")),
        ("zonos3_small.residual.type", Meta::Str("block_attnres")),
        ("zonos3_small.attention.layer_norm_rms_epsilon", Meta::F32(1e-5)),
        ("zonos3_small.attention.qk_norm_epsilon", Meta::F32(1e-6)),
        ("zonos3_small.rope.freq_base", Meta::F32(10000.)),
        ("zonos3_small.logit_softcap", Meta::F32(15.)),
    ];
    let ints = [
        ("block_count", 8),
        ("embedding_length", d),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("head_dim", 8),
        ("gdn.head_count_k", 2),
        ("gdn.head_count", 4),
        ("gdn.head_dim", 8),
        ("gdn.conv_kernel", 4),
        ("feed_forward_length", 64),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_latent_length", d),
        ("expert_feed_forward_length", d),
        ("attnres.block_layers", 4),
        ("moe.start_layer", 1),
        ("context_length", 16384),
        ("tokenizer.offset", 4),
        ("tokenizer.bos", 2),
        ("tokenizer.eos", 3),
        ("chat_format", 1),
        ("n_codebooks", BOOKS),
        ("audio_vocab", AUDIO),
        ("audio_pad_id", AUDIO - 1),
        ("eoa_id", AUDIO - 2),
        ("codebook_size", AUDIO - 2),
        ("context_codebooks", 2),
        ("text_vocab", TEXT),
    ];
    let names: Vec<_> = ints.iter().map(|(k, _)| format!("zonos3_small.{k}")).collect();
    meta.extend(names.iter().zip(ints).map(|(name, (_, v))| (name.as_str(), Meta::U32(v as u32))));
    let bytes = gguf_bytes_as(&meta, &t.list, &|name, s| {
        if name.contains("_exps.") {
            Some(GgmlType::Q4_0)
        } else if s.len() == 2 && s[1] >= 32 && !name.contains("router") && !name.contains("attnres") {
            Some(GgmlType::Q8_0)
        } else {
            None
        }
    });
    std::fs::write(path, bytes)?;
    Ok(())
}

#[test]
fn chunked_prefill_keeps_attention_and_delta_state() -> Result<()> {
    let path = crate::testdir::path("zonos3-small-lm.gguf");
    write(&path, "{}")?;
    let g = Gg::open(&path, "zonos3_small")?;
    let mut m = Lm::load(&g, true)?;
    drop(g);
    let mut tokens = [[4097; 11]; 7];
    for (i, t) in tokens.iter_mut().enumerate() {
        t[10] = (100 + i) as u32;
    }
    tokens[6] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, TEXT as u32];
    let row: Vec<_> = (0..m.dim()).map(|i| i as f32 - 16.).collect();
    let full = m.forward(&mut State::default(), &tokens, &[(3, &row)])?;
    let mut s = State::default();
    let mut chunked = m.forward(&mut s, &tokens[..2], &[])?;
    chunked.extend(m.forward(&mut s, &tokens[2..6], &[(1, &row)])?);
    let last = m.forward(&mut s, &tokens[6..], &[])?;
    chunked.extend_from_slice(&last);
    assert!(full.iter().zip(chunked).all(|(a, b)| (a - b).abs() < 1e-4));
    assert_eq!(s.pos, 7);
    let (audio, text) = (m.audio(&last), m.text(&last));
    assert_eq!(audio.len(), 40980);
    assert_eq!(text.len(), 41088);
    // Zyphra's zonos3.reference.forward on this dequantized GGUF, the
    // same token rows and reference override, in one f32 CPU pass.
    for (logits, expected) in [
        (&audio, [-0.05717214, 0.08730539, -0.17969887]),
        (&text, [0.05213162, 0.2544147, 0.17861378]),
    ] {
        for (i, want) in [0, 4096, logits.len() - 1].into_iter().zip(expected) {
            assert!((logits[i] - want).abs() < 1e-4, "logit {i}: {} vs {want}", logits[i]);
        }
    }
    assert!(m.forward(&mut s, &tokens[..1], &[(1, &row)]).is_err());
    assert!(m.forward(&mut s, &[[4098; 11]], &[]).is_err());
    assert_eq!(s.pos, 7);
    m.exact = false;
    let hidden = m.forward(&mut State::default(), &tokens[..1], &[])?;
    assert!(hidden.iter().all(|v| v.is_finite()));
    Ok(())
}
