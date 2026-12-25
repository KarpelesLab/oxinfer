//! The release's prompt enhancer (`PromptEncoder(enhance_first_prompt=True)`,
//! `LTXGemmaTextEncoder.enhance_t2v` / `enhance_i2v`): a Gemma instruct model rewrites a short
//! prompt into a detailed audio-visual caption in the style of the training captions; with a
//! conditioning image, the image goes first in the user turn. The model's family picks the
//! settings (`_default_generation_kwargs`, `_default_system_prompt`):
//!
//! - Gemma 4: the release's `gemma4_*_system_prompt.txt` and greedy decoding up to 600 tokens
//!   with no 5-token sequence twice (`no_repeat_ngram_size`, the prompt included). LTX-2.5's own
//!   text encoder is not an instruct model, so the reference takes a separate one
//!   (`--prompt-enhancer-gemma-root`, e.g. Gemma 4 E2B-it); so does oxinfer (any Gemma 4
//!   instruct model it runs, by name or path).
//! - Gemma 3: `gemma3_*_system_prompt.txt` and sampling (temperature 0.7, the model's
//!   `generation_config` top-k 64 and top-p 0.95, seed 42) up to 512 tokens. LTX-2.3's text
//!   encoder is Gemma 3 12B it, which the reference enhances with itself.
//!
//! The system prompts are Apache-2.0, from github.com/Lightricks/LTX-2.

use super::Image;
use crate::engine::{Engine, EngineOptions, Message, SamplingParams};
use crate::generate::Flow;
use anyhow::{Context, Result};

/// The text-to-video system prompt (`default_gemma4_t2v_system_prompt`).
pub const T2V_SYSTEM_PROMPT: &str = include_str!("prompts/gemma4_t2v_system_prompt.txt");
/// The image-to-video system prompt (`default_gemma4_i2v_system_prompt`).
pub const I2V_SYSTEM_PROMPT: &str = include_str!("prompts/gemma4_i2v_system_prompt.txt");
/// Gemma 3's (`default_gemma3_t2v_system_prompt`, `default_gemma3_i2v_system_prompt`).
pub const GEMMA3_T2V_SYSTEM_PROMPT: &str = include_str!("prompts/gemma3_t2v_system_prompt.txt");
pub const GEMMA3_I2V_SYSTEM_PROMPT: &str = include_str!("prompts/gemma3_i2v_system_prompt.txt");
/// `GEMMA3_ENHANCE_GENERATION_KWARGS`: sampling at 0.7 up to 512 tokens.
pub const GEMMA3_TEMPERATURE: f32 = 0.7;
pub const GEMMA3_MAX_TOKENS: usize = 512;
/// `PromptEncoder`'s `enhance_prompt_seed`.
pub const SEED: u64 = 42;
/// The reference's default enhancer: Gemma 4 E2B-it.
pub const DEFAULT_ENHANCER: &str = "google/gemma-4-E2B-it";
/// `GEMMA4_ENHANCE_GENERATION_KWARGS["max_new_tokens"]`.
pub const MAX_TOKENS: usize = 600;
/// `GEMMA4_ENHANCE_GENERATION_KWARGS["no_repeat_ngram_size"]`: no 5 tokens twice in the
/// sequence (the prompt included).
pub const NO_REPEAT_NGRAM: usize = 5;

/// `clean_response`: curly quotes and dashes made plain, leading non-letters dropped.
pub fn clean_response(text: &str) -> String {
    let t: String = text
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '\u{2032}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2014}' | '\u{2013}' | '\u{2212}' => '-',
            '\u{a0}' => ' ',
            c => c,
        })
        .collect();
    match t.char_indices().find(|(_, c)| c.is_alphabetic()) {
        Some((i, _)) => t[i..].to_string(),
        None => t,
    }
}

/// `prompt` enhanced by the instruct model `enhancer` (a repository id, folder or file oxinfer
/// loads as a chat model): with `image`, the image-to-video form.
pub fn enhance(enhancer: &str, prompt: &str, image: Option<&Image>, cache_dir: Option<&std::path::Path>) -> Result<String> {
    let opts = EngineOptions {
        cache_dir: cache_dir.map(|p| p.to_path_buf()),
        ..EngineOptions::default()
    };
    let mut engine = Engine::load(enhancer, &opts).with_context(|| format!("the prompt enhancer {enhancer}"))?;
    let gemma3 = matches!(engine.info().model_type.as_str(), "gemma3" | "gemma3_text");
    let (t2v, i2v) = if gemma3 {
        // `GEMMA3_ENHANCE_GENERATION_KWARGS` on the model's `generation_config` (top-k 64,
        // top-p 0.95), seeded as the reference's `torch.manual_seed(42)` (a different stream).
        engine.set_sampling(SamplingParams {
            temperature: GEMMA3_TEMPERATURE,
            top_k: 64,
            top_p: 0.95,
            seed: SEED,
            ..SamplingParams::default()
        });
        engine.config_mut().max_tokens = GEMMA3_MAX_TOKENS;
        (GEMMA3_T2V_SYSTEM_PROMPT, GEMMA3_I2V_SYSTEM_PROMPT)
    } else {
        engine.set_sampling(SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        });
        engine.config_mut().max_tokens = MAX_TOKENS;
        engine.config_mut().no_repeat_ngram = NO_REPEAT_NGRAM;
        (T2V_SYSTEM_PROMPT, I2V_SYSTEM_PROMPT)
    };
    engine.config_mut().think = false;
    let mut tmp = None;
    let messages = match image {
        None => vec![Message::system(t2v), Message::user(format!("user prompt: {prompt}"))],
        Some(img) => {
            let f = crate::testdir::runtime("ltx-enhance.png")?;
            std::fs::write(&f, crate::png::encode_rgb(img.width, img.height, &img.rgb))?;
            tmp = Some(f.clone());
            let media = crate::engine::Attachments {
                images: vec![f],
                ..Default::default()
            };
            vec![
                Message::system(i2v),
                Message::user(format!("User Raw Input Prompt: {prompt}.")).with_media(media),
            ]
        }
    };
    let r = engine.chat(&messages, &mut |_| Flow::Continue);
    if let Some(f) = tmp {
        let _ = std::fs::remove_file(f);
    }
    Ok(clean_response(r?.text.trim()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn clean() {
        assert_eq!(
            super::clean_response("  \u{201c}A dog\u{2019}s run \u{2014} fast"),
            "A dog's run - fast"
        );
        assert!(super::T2V_SYSTEM_PROMPT.len() > 1000 && super::I2V_SYSTEM_PROMPT.len() > 1000);
        assert!(super::GEMMA3_T2V_SYSTEM_PROMPT.len() > 1000 && super::GEMMA3_I2V_SYSTEM_PROMPT.len() > 1000);
    }
}
