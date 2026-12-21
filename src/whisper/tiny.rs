//! A tiny random Whisper checkpoint (float32 noise from a fixed-seed generator: deterministic,
//! meaningless) for the tests of the model, the transcription API and the loaders without a
//! real one ([`write`]).

use anyhow::Result;
use std::collections::BTreeMap;
use std::path::Path;

/// Token ids of the tiny model: text 0..100, then the special tokens and 1501 timestamps.
pub const EOT: u32 = 100;
pub const SOT: u32 = 101;
pub const NO_TIMESTAMPS: u32 = 108;
pub const TS: u32 = 109;
pub const VOCAB: usize = TS as usize + 1501;
pub const D: usize = 64;

/// Adds a random tensor: name, shape, scale and offset of its values.
type Add<'a> = dyn FnMut(&str, &[usize], f32, f32) + 'a;

struct Rng(u64);

impl Rng {
    /// Uniform in [-1, 1).
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// Writes a 2 + 2 layer Whisper with `d_model` 64, `heads` attention heads and random weights
/// in the Hugging Face layout into the folder `dir` (`config.json`, `generation_config.json`,
/// `tokenizer.json`, `model.safetensors`).
pub fn write(dir: &Path, heads: usize) -> Result<()> {
    let config = serde_json::json!({
        "model_type": "whisper", "d_model": D, "encoder_layers": 2, "decoder_layers": 2,
        "encoder_attention_heads": heads, "decoder_attention_heads": heads, "encoder_ffn_dim": 2 * D,
        "decoder_ffn_dim": 2 * D, "num_mel_bins": 80, "vocab_size": VOCAB,
        "max_source_positions": 1500, "max_target_positions": 448,
    });
    std::fs::write(dir.join("config.json"), config.to_string())?;
    let generation = serde_json::json!({
        "eos_token_id": EOT, "decoder_start_token_id": SOT, "no_timestamps_token_id": NO_TIMESTAMPS,
        "prev_sot_token_id": 106, "is_multilingual": true,
        "lang_to_id": {"<|en|>": 102, "<|fr|>": 103},
        "task_to_id": {"translate": 104, "transcribe": 105},
        "suppress_tokens": [1, 2, 101, 102, 103, 104, 105, 106, 107],
        "begin_suppress_tokens": [0, EOT],
        "max_initial_timestamp_index": 50, "max_length": 448,
        "alignment_heads": [[1, 0], [1, 1]],
    });
    std::fs::write(dir.join("generation_config.json"), generation.to_string())?;
    let mut vocab = serde_json::Map::new();
    for i in 0..100 {
        vocab.insert(format!("w{i}"), i.into());
    }
    vocab.insert("<|endoftext|>".into(), EOT.into());
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"},
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string())?;

    // The tensors, as a safetensors file.
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let mut add = |name: &str, shape: &[usize], scale: f32, offset: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| offset + scale * rng.next()).collect();
        tensors.insert(name.to_string(), (shape.to_vec(), v));
    };
    let norm = |add: &mut Add, p: &str| {
        add(&format!("{p}.weight"), &[D], 0.2, 1.0);
        add(&format!("{p}.bias"), &[D], 0.1, 0.0);
    };
    let linear = |add: &mut Add, p: &str, n_out: usize, n_in: usize, bias: bool| {
        add(&format!("{p}.weight"), &[n_out, n_in], 0.25, 0.0);
        if bias {
            add(&format!("{p}.bias"), &[n_out], 0.1, 0.0);
        }
    };
    let attn = |add: &mut Add, p: &str| {
        linear(add, &format!("{p}.q_proj"), D, D, true);
        linear(add, &format!("{p}.k_proj"), D, D, false);
        linear(add, &format!("{p}.v_proj"), D, D, true);
        linear(add, &format!("{p}.out_proj"), D, D, true);
    };
    add("model.encoder.conv1.weight", &[D, 80, 3], 0.2, 0.0);
    add("model.encoder.conv1.bias", &[D], 0.1, 0.0);
    add("model.encoder.conv2.weight", &[D, D, 3], 0.2, 0.0);
    add("model.encoder.conv2.bias", &[D], 0.1, 0.0);
    add("model.encoder.embed_positions.weight", &[1500, D], 0.5, 0.0);
    add("model.decoder.embed_positions.weight", &[448, D], 0.5, 0.0);
    add("model.decoder.embed_tokens.weight", &[VOCAB, D], 0.5, 0.0);
    norm(&mut add, "model.encoder.layer_norm");
    norm(&mut add, "model.decoder.layer_norm");
    for l in 0..2 {
        let p = format!("model.encoder.layers.{l}");
        norm(&mut add, &format!("{p}.self_attn_layer_norm"));
        attn(&mut add, &format!("{p}.self_attn"));
        norm(&mut add, &format!("{p}.final_layer_norm"));
        linear(&mut add, &format!("{p}.fc1"), 2 * D, D, true);
        linear(&mut add, &format!("{p}.fc2"), D, 2 * D, true);
        let p = format!("model.decoder.layers.{l}");
        norm(&mut add, &format!("{p}.self_attn_layer_norm"));
        attn(&mut add, &format!("{p}.self_attn"));
        norm(&mut add, &format!("{p}.encoder_attn_layer_norm"));
        attn(&mut add, &format!("{p}.encoder_attn"));
        norm(&mut add, &format!("{p}.final_layer_norm"));
        linear(&mut add, &format!("{p}.fc1"), 2 * D, D, true);
        linear(&mut add, &format!("{p}.fc2"), D, 2 * D, true);
    }
    // Closer to a trained model's output than uniform noise over a vocabulary that is mostly
    // timestamps: quieter timestamp rows, and a louder <|endoftext|> so that sequences end.
    let embed = &mut tensors.get_mut("model.decoder.embed_tokens.weight").unwrap().1;
    embed[TS as usize * D..].iter_mut().for_each(|v| *v *= 0.3);
    embed[EOT as usize * D..(EOT as usize + 1) * D].iter_mut().for_each(|v| *v *= 1.6);
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, (shape, v)) in &tensors {
        let start = data.len();
        data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut head = serde_json::Value::Object(header).to_string().into_bytes();
    while !head.len().is_multiple_of(8) {
        head.push(b' ');
    }
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head);
    file.extend(data);
    std::fs::write(dir.join("model.safetensors"), file)?;
    Ok(())
}
