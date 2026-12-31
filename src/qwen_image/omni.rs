//! The Chatrlabs repository contains several alternative transformers.
//! The bare ID selects one merged transformer, plus the standard Qwen-Image-2.1
//! components. Keep the two origins explicit for download planning and verification.

use std::path::Path;

pub const REPO: &str = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized";
#[cfg(feature = "hf")]
pub(crate) const BASE: &str = "Qwen/Qwen-Image-2.1";
pub const TRANSFORMER: &str = "omni_v0.2/qwen-image-2.1-omni-v0.2-Q4_K_M.gguf";

// The published Qwen-Image-2.1 layout. None of the base transformer's 14 GB
// of weights are needed. Write model_index.json last so a partial download
// does not look like a complete diffusers pipeline.
pub(crate) const BASE_FILES: &[&str] = &[
    "transformer/config.json",
    "scheduler/scheduler_config.json",
    "processor/added_tokens.json",
    "processor/merges.txt",
    "processor/preprocessor_config.json",
    "processor/special_tokens_map.json",
    "processor/tokenizer.json",
    "processor/tokenizer_config.json",
    "processor/video_preprocessor_config.json",
    "processor/vocab.json",
    "text_encoder/config.json",
    "text_encoder/generation_config.json",
    "text_encoder/model.safetensors.index.json",
    "text_encoder/model-00001-of-00004.safetensors",
    "text_encoder/model-00002-of-00004.safetensors",
    "text_encoder/model-00003-of-00004.safetensors",
    "text_encoder/model-00004-of-00004.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "model_index.json",
];

pub(crate) fn ready(dir: &Path) -> bool {
    dir.join("model_index.json").is_file() && dir.join(TRANSFORMER).is_file() && BASE_FILES.iter().all(|name| dir.join(name).is_file())
}
