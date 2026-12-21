//! A tiny random Orpheus checkpoint (a two-layer Llama of width 32 whose vocabulary holds the
//! audio codes, with [`crate::snac::tiny`]'s decoder; uniform noise from a fixed-seed generator:
//! deterministic, meaningless) for the tests of the loaders without a released one
//! ([`write`], [`run`]).

use super::*;
use serde_json::json;

/// Writes the checkpoint into the folder `dir` (`config.json`, `tokenizer.json`,
/// `model.safetensors`) and the SNAC decoder into `dir/snac`.
pub fn write(dir: &Path) -> Result<()> {
    let (h, heads, kv, hd, inter, layers) = (32usize, 2usize, 1usize, 16usize, 48usize, 2usize);
    let vocab = (AUDIO_BASE + FRAME_TOKENS as u32 * CODES) as usize + 8;
    let cfg = json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": h,
        "intermediate_size": inter, "num_hidden_layers": layers, "num_attention_heads": heads,
        "num_key_value_heads": kv, "head_dim": hd, "vocab_size": vocab, "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0, "hidden_act": "silu", "attention_bias": false,
        "max_position_embeddings": 4096, "tie_word_embeddings": true,
        "bos_token_id": 128000, "eos_token_id": END_OF_SPEECH,
    });
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    let tok = crate::inkling::tiny::byte_tokenizer(&["<|begin_of_text|>", "<|eot_id|>"], 128000);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    let mut t = crate::flux::tiny::Tensors::new(0x0f);
    t.add("model.embed_tokens.weight", &[vocab, h], 0.6, 0.0);
    t.add("model.norm.weight", &[h], 0.2, 1.0);
    for l in 0..layers {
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
            t.add(&format!("{p}.{n}.weight"), &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            t.add(&format!("{p}.{n}.weight"), &[h], 0.2, 1.0);
        }
    }
    t.write(&dir.join("model.safetensors"))?;
    let snac = dir.join("snac");
    std::fs::create_dir_all(&snac)?;
    crate::snac::tiny::write(&snac);
    Ok(())
}

/// Loads the checkpoint of the folder `dir` ([`write`]) on the CPU and speaks a few frames.
pub fn run(dir: &Path) -> Result<()> {
    let o = SpeakerOptions {
        device: crate::platform::DevicePref::Cpu,
        ..Default::default()
    };
    let s = Speaker::load_dirs(dir, &dir.join("snac"), &o)?;
    let so = SpeakOptions {
        max_tokens: 3 * FRAME_TOKENS,
        seed: 1,
        ..Default::default()
    };
    s.speak("hi", &so)?;
    Ok(())
}
