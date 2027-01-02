//! Inference tools. All execution goes back through the authenticated API.
//! The multipart adapter preserves file IDs, order and mixed inline uploads.
use super::super::ApiResponse;
use super::{Context, failure, success, tool};
use serde_json::{Value, json};
use std::fmt::Write as _;

pub(super) fn tools(has_files: bool, profiles: bool) -> Vec<Value> {
    let text = json!({"type":"string"});
    let number = json!({"type":"number"});
    let int = json!({"type":"integer"});
    let flag = json!({"type":"boolean"});
    let media = |inline, stored| if has_files { stored } else { inline };
    let messages = json!({"type":"array","items":{"type":"object"},"minItems":1,
        "description":media("Conversation turns. Use text and image_url parts for vision. Supply inline data URLs for images or videos.", "Conversation turns, e.g. [{\"role\":\"user\",\"content\":\"Hello\"}]. For vision use text and image_url parts. Set image_url.url to a file_id, an earlier image_id from this server and key or a data:image/png;base64,… URL. Audio and video inputs accept file IDs too. In Anthropic image blocks use source.type=url and source.url.")});
    let functions = json!({"type":"array","items":{"type":"object"},"description":"Native tool definitions. The caller executes any returned calls and supplies their results on the next turn."});
    let inputs = json!({"type":["string","array"],"description":"Text or a list of native input items."});
    let file = json!({"type":"string","description":media("Base64 file contents or a data:MIME;base64,… URL.", "A ready file_id, base64 file contents or a data:MIME;base64,… URL.")});
    let files = json!({"oneOf":[file,{"type":"array","items":file,"minItems":1}]});
    let picture = json!({"type":"string","description":media("Inline base64 or a data:image/... URL.", "A ready file_id, an earlier image_id from the same server and API key, inline base64 or a data:image/... URL.")});
    let refs = json!({"type":"array","items":{"type":"string"},"description":media("Media data URLs in order.", "Media file IDs in order. Images may also be earlier image_id values. Use data: URLs for inline media.")});
    let file_mode = json!({"enum":["inline","reference"],"default":"inline","description":"Use reference for temporary file IDs and signed download URLs without inline media."});
    let mut out = Vec::new();
    let mut inference = |name: &str, desc: &str, mut props: Value, required: &[&str]| {
        props["model"] = json!({"type":"string","minLength":1,"description":"Served model ID."});
        props["params"] = json!({"type":"object","description":"Additional native API body fields. Omit streaming options. Do not repeat fields supplied above."});
        if profiles && name == "chat" {
            props["profile"] = json!({"type":"string","minLength":1,"maxLength":64,"description":"Opt in to local profile logging for this base model and use its adapter if present. Stores prompt and reply tokens on disk. Get user consent before enabling."});
            props["profile_session"] = json!({"type":"string","minLength":1,"maxLength":128,"description":"Optional conversation name for a profile, for use with oxinfer_episodes and oxinfer_record_outcome. Use a unique name without spaces."});
        }
        let media_job = has_files && inference_path(name).is_some_and(super::super::files::jobs::supported);
        if media_job {
            let hint = if inference_path(name).is_some_and(super::super::files::jobs::document) {
                "Return a job ID immediately. Use oxinfer_media_job for progress and the transcript or page in result. Large results use a file_id and download_url."
            } else {
                "Return a job ID immediately. Use oxinfer_media_job to check progress and get file IDs when complete. Omit file_mode or use reference."
            };
            props["async"] = json!({"type":"boolean","description":hint});
        }
        if media_job || matches!(name, "responses" | "generate_video") {
            props["callback_url"] = json!({"type":"string","format":"uri","maxLength":2048,"pattern":"^https://","description":"Optional HTTPS endpoint for one POST with job id, terminal status and relative result paths. Only use a receiver the user requests. For Responses set background=true. No prompts, media or API keys are sent."});
        }
        if matches!(name, "chat" | "messages" | "responses" | "count_tokens") {
            props["pan_and_scan"] = json!({"type":"boolean","description":"Include detail crops for large MiniCPM-o images or elongated Gemma 3 images. Off by default. Chat and Responses also accept per-message settings."});
            props["max_soft_tokens"] = json!({"type":"integer","minimum":0,"maximum":65536,"description":"Image token budget per photo, model specific. Zero uses the model default."});
        }
        if has_files
            && matches!(
                name,
                "chat"
                    | "generate_image"
                    | "edit_image"
                    | "speech"
                    | "isolate_audio"
                    | "detect_speech"
                    | "separate_audio"
                    | "segment"
                    | "depth"
                    | "embeddings"
                    | "world"
            )
        {
            props["file_mode"] = file_mode.clone();
        }
        let hint = if has_files {
            match name {
                "chat" | "embeddings" => " Use a file_id in place of base64 audio.",
                "responses" => " An input_image part accepts file_id or an earlier image_id as image_url.",
                "messages" => " Images can use a file_id.",
                "detect_speech" => " With clips and file_mode=reference pass a segment's file_id directly to oxinfer_transcribe as file.",
                "world" => " Prefer file_mode=reference.",
                "generate_video" => " Media fields accept file IDs. Frames and image references can also use image_id.",
                _ => "",
            }
        } else {
            ""
        };
        let mut keys = if name == "world" { Vec::new() } else { vec!["model"] };
        keys.extend_from_slice(required);
        out.push(tool(&format!("oxinfer_{name}"), &format!("{desc}{hint}"), props, &keys, false));
    };
    inference(
        "chat",
        "Generate a chat reply. Supply prompt for one turn or OpenAI messages for history, attachments and tool results. Match user parts to capabilities: image_url for image-input, video_url for video-input, input_audio with base64 data and format for audio-input. ZONOS3-Small takes text history, accepts up to one recording in the last user message and returns text. Use response_format for structured output on supported chat models. On speech-to-speech models, supply a user input_audio part and modalities of [\"text\",\"audio\"].",
        json!({"prompt":text,"system":text,"messages":messages,"tools":functions,"tool_choice":{"type":["string","object"]},
            "caption":{"type":"boolean","description":"ZONOS3-Small. Describe the current recording without a system prompt."},
            "modalities":{"type":"array","items":{"enum":["text","audio"]}},
            "audio":{"type":"object","properties":{"voice":text,"format":{"enum":["wav","pcm16"]},"voice_reference":{"type":"string","description":media("Haru only. Use an audio data URL.", "Haru only. Upload a clip and supply its file_id or use an audio data URL.")}}},
            "response_format":{"type":"object","examples":[{"type":"json_object"},{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}}}]},
            "temperature":number,"top_k":int,"top_p":number,"max_tokens":int,"max_completion_tokens":int,"seed":int,"reasoning_effort":{"type":["string","integer"]},"enable_thinking":flag,"thinking_budget":int}),
        &[],
    );
    inference(
        "complete",
        "Continue a raw prompt or token IDs. Supply suffix for fill-in-the-middle on a compatible model.",
        json!({"prompt":{"type":["string","array"]},"suffix":text,"max_tokens":int,"temperature":number,"seed":int,"echo":flag}),
        &["prompt"],
    );
    inference(
        "responses",
        "Create an OpenAI Response from text or input items. Use text.format for structured output, store for later retrieval and previous_response_id to continue. With response storage enabled, set background to poll with oxinfer_stored_response or cancel with oxinfer_cancel_response.",
        json!({"input":inputs,"instructions":text,"tools":functions,"text":{"type":"object","examples":[{"format":{"type":"json_object"}}]},"previous_response_id":text,"store":flag,"background":flag,
            "max_output_tokens":int,"temperature":number}),
        &["input"],
    );
    inference(
        "messages",
        "Generate an Anthropic Messages reply. Use native image, tool_use and tool_result content blocks.",
        json!({"messages":{"type":"array","items":{"type":"object"}},"system":{"type":["string","array"]},"max_tokens":int,"tools":functions,"temperature":number}),
        &["messages"],
    );
    inference(
        "count_tokens",
        "Count tokens before generation. Supply messages for Anthropic Messages or input for OpenAI Responses, with matching native options. Include previous_response_id with input to count stored history.",
        json!({"messages":{"type":"array","items":{"type":"object"}},"input":inputs,"previous_response_id":text,"system":{"type":["string","array"]},"instructions":text,"tools":functions}),
        &[],
    );
    inference(
        "tokenize",
        "Encode a raw prompt or messages rendered with the model's chat template. Use count_only for just the count and context limit. Set return_token_strs for token pieces.",
        json!({"prompt":text,"messages":messages,"suffix":text,"count_only":flag,"return_token_strs":flag,"add_special_tokens":flag,"parse_special":flag}),
        &[],
    );
    inference(
        "detokenize",
        "Decode model token IDs to text.",
        json!({"tokens":{"type":"array","items":{"type":"integer","minimum":0}},"skip_special_tokens":flag}),
        &["tokens"],
    );
    inference(
        "embeddings",
        "Embed text, token IDs, batches or GigaAM input_audio parts in input order. Models with audio-input and embeddings take {\"type\":\"input_audio\",\"input_audio\":{\"data\":\"BASE64\",\"format\":\"wav\"}}. Set params.pooling to none for per-frame vectors. For BGE-M3 include sparse for [token ID, weight] pairs or colbert for one vector per token after the first. Prefer short inputs for ColBERT.",
        json!({"input":{"type":["string","array","object"]},"dimensions":int,"encoding_format":{"enum":["float","base64"]},"prompt_name":text,
               "include":{"type":"array","items":{"enum":["sparse","colbert"]},"uniqueItems":true}}),
        &["input"],
    );
    inference(
        "rerank",
        "Rank documents with a rerank model or text embedding model. Embeddings default to dense cosine. For BGE-M3 combine dense, sparse and colbert weights. Scores are model-specific. Higher is better.",
        json!({"query":text,"documents":{"type":"array","minItems":1,"maxItems":128,"items":{"type":["string","object"]}},
               "instruction":text,"top_n":int,"max_length":int,"return_documents":flag,
               "weights":{"type":"object","properties":{"dense":number,"sparse":number,"colbert":number},"additionalProperties":false,
                 "description":"Embedding models only. Nonnegative relative weights. Omitted heads get zero weight. At least one must be positive."},
               "dimensions":int,"query_prompt_name":text,"document_prompt_name":text}),
        &["query", "documents"],
    );
    inference(
        "decide",
        "Ask one typed question. Models tagged choice, including Ajax-Router, take kind=choice and text or JSON state. Put the latest field last. Supply 1 to max_options strings such as tool names with short descriptions. Ajax-Router scores up to 93 options, its thinking adapter up to 5. JEV and GEV take choice (2–256 options), noul (yes/no) or score (0–5). Only vision models take images.",
        json!({"kind":{"enum":["noul","score","choice"]},"state":{},"question":text,"options":{"type":"array","items":text,"minItems":1,"maxItems":256},
            "attachments":{"type":"object","properties":{"images":refs,"max_soft_tokens":{"type":"integer","minimum":0}}},"strategy":text}),
        &["kind", "state", "question"],
    );
    inference(
        "cua_act",
        "Propose the next GUI actions from a task and a PNG or JPEG screenshot. Nothing executes. Review status, plan.actions (normalized 0–1 coordinates) and plan.terminal before acting. For the next step supply a fresh screenshot and only confirmed history. Dual mode lets SkyCUA choose between fast prediction and reasoning.",
        json!({"task":{"type":"string","minLength":1},"image":picture,
            "domain":{"enum":["desktop","browser","mobile","grounding"],"default":"desktop"},
            "mode":{"enum":["skycua_dual","skycua_fast","native_think","native_no_think"],"default":"skycua_dual"},
            "max_new_tokens":{"type":"integer","minimum":1,"maximum":16384},
            "episode_id":text,"request_id":text,"step":{"type":"integer","minimum":0},
            "history":{"type":"array","items":{"type":"object"},"description":"Confirmed steps in order, each with step, accepted_route (route.accepted), plan and optional feedback."},
            "history_frames":{"type":"array","items":picture,"maxItems":9,"description":"Pre-action screenshots aligned with the last history entries, oldest first."},
            "routing":{"type":"object"},"context":{"type":"object"},"capabilities":{"type":"array","items":text}}),
        &["task", "image"],
    );
    inference(
        "systemone",
        "Answer Clef-2 typed questions about a state. Key questions by ID and supply optional image or video references.",
        json!({"state":{"description":"Text or JSON record."},"questions":{"type":"object"},"images":refs,"videos":refs}),
        &["state", "questions"],
    );
    inference(
        "perturbations",
        "Run a native CellGemma prediction request. Supply the checkpoint's decoder and a perturbation description or native fields in params.",
        json!({"decoder":text,"perturbation":text,"control":{},"seed":int}),
        &["decoder"],
    );

    let mut image = json!({"prompt":text,"negative_prompt":text,"size":{"type":"string","description":"WIDTHxHEIGHT, e.g. 1024x512 for a panorama."},
        "background":{"enum":["auto","opaque","transparent"],"description":"Qwen-Image-2.1 only. Keep the PNG alpha channel with transparent."},
        "steps":{"type":"integer","minimum":1},"seed":{"type":["integer","string"],"description":"Unsigned 64-bit integer. Reuse seed_str for exact replay."},
        "sampler":{"type":"string","description":format!("Stable Diffusion 1.x/2.x/XL takes {}. DPMS = dpmpp_2m. Spot's = dpmpp_2m_sde_karras. LCM-LoRA defaults to 4 steps and guidance 1. MOSS-Image takes euler or er_sde. Omit to use the model default.",crate::sd::sched::Sampler::NAMES)},
        "clip_skip":{"type":"integer","minimum":1,"description":"SD 1.x CLIP layer counted from the end. 1 uses the final layer, 2 the penultimate. See sd.clip_skip_max."},
        "prompt_syntax":{"enum":["plain","compel","compel-truncate"],"description":"Stable Diffusion only. Use compel for weighted or long prompts, compel-truncate for one text chunk."},
        "loras":{"type":"array","maxItems":8,"description":"Stable Diffusion only. Apply these adapters in order for this request. Use each ID once from this model's lora_ids in oxinfer_models. Omit for the configured default.",
            "items":{"type":"object","additionalProperties":false,"required":["id"],"properties":{
                "id":{"type":"string","minLength":1},"scale":{"type":"number","minimum":-4,"maximum":4,"default":1}}}},
        "control_image":{"oneOf":[picture,{"type":"array","items":picture,"minItems":1}],"description":"A control map for configured FLUX or Qwen ControlNet. Qwen generation can combine several maps."},
        "control_scale":{"type":["number","array"],"items":number,"description":"Qwen ControlNet scale for all maps or one per map."},
        "control_start":{"type":"number","minimum":0,"maximum":1},"control_end":{"type":"number","minimum":0,"maximum":1},
        "mask":picture,
        "guidance":number,"n":{"type":"integer","minimum":1,"maximum":10}});
    for (name, description, min) in [
        (
            "original_size",
            "SDXL source [height,width] in pixels. Filter oxinfer_models by size-conditioning. Defaults to the output size.",
            1,
        ),
        (
            "target_size",
            "SDXL target [height,width] hint. Use size for actual output dimensions.",
            1,
        ),
        (
            "crops_coords_top_left",
            "SDXL crop offset [top,left] in pixels. Defaults to [0,0].",
            0,
        ),
    ] {
        let pair = json!({"type":"array","minItems":2,"maxItems":2,"items":{"type":"integer","minimum":min}});
        image[name] = pair.clone();
        image[name]["description"] = json!(description);
        let negative = format!("negative_{name}");
        image[negative.as_str()] = pair;
        image[negative.as_str()]["description"] = json!(format!("SDXL override of {name} for guidance > 1. Defaults to {name}."));
    }
    if has_files {
        image["keep_image"] = json!({"type":"boolean","default":true,"description":"Inline mode only. Retain PNGs in bounded memory for up to 30 minutes for reuse by image_id."});
    }
    let mut generation = image.clone();
    generation["hires_fix"] = json!({"type":"boolean","description":"SD 1.x text-to-image only. Upscale the first image then refine with the same seed and prompt settings. Check sd.hires_fix in oxinfer_models. Any hires option enables it."});
    generation["hires_scale"] = json!({"type":"number","exclusiveMinimum":1,"maximum":4,"description":"Default 1.5. Both sides of size round after scaling to the nearest sd.size_multiple, at most 4096."});
    generation["hires_steps"] =
        json!({"type":"integer","minimum":1,"maximum":200,"description":"Full second schedule length, default 36."});
    generation["hires_strength"] = json!({"type":"number","exclusiveMinimum":0,"maximum":1,"description":"Fraction of second schedule to run. Default 0.5 runs 18 of 36 steps. Leave at least one step."});
    inference(
        "generate_image",
        "Generate one or more PNG images from text. Choose the configured panorama model for a 2:1 HunyuanWorld scene.",
        generation,
        &["prompt"],
    );
    image["image"] = json!({"oneOf":[picture,{"type":"array","items":picture,"minItems":1}]});
    image["strength"] = number.clone();
    image["image_guidance"] = json!({"type":"number","minimum":0,"description":"InstructPix2Pix source adherence (default 1.5, active with guidance > 1 and image_guidance >= 1) or Nemotron Image edit guidance."});
    image["layers"] = json!({"type":"integer","minimum":1,"maximum":8,"default":4,"description":"Qwen-Image-Layered only. Return this many RGBA layers ordered back to front."});
    image["resolution"] = json!({"type":"integer","enum":[640,1024],"description":"Working resolution for layer decomposition."});
    inference(
        "edit_image",
        "Edit one or more images. Supply a prompt for an edit. Panorama inpainting needs a matching mask, white where repainting is desired. For layer-decomposition use one image, optional caption as prompt, and omit size, mask and n.",
        image,
        &["image"],
    );
    inference(
        "detect_language",
        "Rank the languages spoken in the first 30 seconds of each recording, using multilingual Whisper. Probabilities are for the full language set. Use the top language as language in oxinfer_transcribe.",
        json!({"file":files,"top_k":{"type":"integer","minimum":1,"maximum":100,"default":5}}),
        &["file"],
    );
    inference(
        "answer_audio",
        "Ask Nemotron 3.5 Transcribe a question about one or more recordings. Returns one text answer per file with token usage and timings. Use oxinfer_transcribe for ordinary transcription.",
        json!({"file":files,"prompt":text,"system":text,"think":{"type":"boolean","default":false},
         "temperature":{"type":"number","minimum":0,"maximum":2},"seed":int,
         "max_new_tokens":{"type":"integer","minimum":1,"maximum":4096},
         "prefill_chunk":{"type":"integer","minimum":1,"maximum":1024,"default":256}}),
        &["file", "prompt"],
    );
    let mut audio = json!({"file":files,"language":text,"prompt":text,"instructions":text,"temperature":number,"top_k":int,"top_p":number,"max_tokens":int,"seed":int,"response_format":{"enum":["json","text","verbose_json","srt","vtt"]},
        "temperatures":{"type":"array","items":{"type":"number","minimum":0,"maximum":2},"minItems":1,"maxItems":10,"description":"Whisper retry schedule, exclusive with temperature."},
        "compression_ratio_threshold":{"type":"number","exclusiveMinimum":0,"description":"Whisper repetition retry threshold."},
        "logprob_threshold":{"type":"number","maximum":0,"description":"Whisper retry below this mean token log probability."},
        "no_speech_threshold":{"type":"number","minimum":0,"maximum":1,"description":"Whisper silence probability cutoff. Also set logprob_threshold."},
        "condition_on_prev_tokens":{"type":"boolean","description":"Whisper carry-over between windows."},
        "prefix":{"type":"string","description":"Whisper first-window text prefix."},
        "suppress_tokens":{"type":"array","items":{"type":"integer","minimum":0},"maxItems":4096,"description":"Whisper or Cohere token IDs. [] clears default suppression."},
        "suppress_blank":{"type":"boolean","default":true,"description":"Whisper first-token blank suppression."},
        "max_new_tokens":{"type":"integer","minimum":1,"maximum":4096,"description":"Up to 448 per Whisper window or 4096 for Nemotron and Cohere."},
        "batch_size":{"type":"integer","minimum":1,"maximum":32,"default":8,"description":"Number of active Whisper inputs."},
        "beam_size":{"type":"integer","minimum":1,"maximum":32,"description":"Whisper beam count at temperature 0."},
        "patience":{"type":"number","exclusiveMinimum":0,"maximum":64,"description":"Whisper only. Requires beam_size."},
        "best_of":{"type":"integer","minimum":1,"maximum":32,"description":"Whisper sample count above temperature 0."},
        "length_penalty":{"type":"number","minimum":0,"maximum":1,"description":"Whisper hypothesis ranking."},
        "timestamp_granularities":{"type":"array","items":{"enum":["word","segment"]}}});
    audio["transcript_mode"] = json!({"enum":["e2e","raw","verbatim","clean"],"description":"Use a value from transcription.modes for Cohere or a dual-head GigaAM."});
    inference(
        "transcribe",
        "Transcribe audio. An emotion-recognition model returns emotion probabilities instead of a transcript. For timestamps choose verbose_json. ZONOS3-Small auto-detects language, accepts instructions and takes up to 300 seconds per file without timestamps. Send several files with json or verbose_json to batch.",
        audio.clone(),
        &["file"],
    );
    audio.as_object_mut().unwrap().remove("transcript_mode");
    audio["target_language"] =
        json!({"type":"string","description":"ZONOS3-Small only. Desired language, e.g. Japanese. Defaults to English."});
    inference(
        "translate",
        "Translate speech to English, or set target_language on ZONOS3-Small. Accepts one or more audio files.",
        audio,
        &["file"],
    );
    let guidance =
        json!({"type":"number","minimum":1,"maximum":5,"description":"ZONOS3-Small speech guidance. Set to 1 to disable this extra pass."});
    inference(
        "speech",
        "Synthesize text or a list of utterances as WAV audio. Use oxinfer_voices for available voices. For voice-cloning, use voice_reference with an exact transcript for each clip unless the model reports voice_reference_text=false. For ZONOS3-Small omit voice and describe the desired voice with instructions, supply up to 16 reference clips in [speaker:1], [speaker:2] order, or set generate=true with only a sound caption as input.",
        json!({"input":{"type":["string","array"]},"voice":{"type":["string","array"]},"voice_reference":files,"voice_reference_text":{"type":["string","array"],"items":text},
            "seed":int,"temperature":number,"top_k":int,"top_p":number,"repetition_penalty":number,"max_tokens":int,
            "instructions":text,"generate":{"type":"boolean","description":"Generate a sound from a caption with a text-to-audio model."},
            "max_frames":{"type":"integer","minimum":1,"maximum":9000,"description":"ZONOS3-Small uses 15 frames per second."},
            "pauses":flag,"reference_cfg":guidance,"instruction_cfg":guidance,"tag_cfg":guidance}),
        &["input"],
    );
    inference(
        "detect_speech",
        "Find speech in up to one hour of audio with GigaAM VAD. Returns start and end times in seconds. Choose chunks to pad, merge and split for transcription. Page through timestamps with next_offset and through clips with next_clip_offset.",
        json!({"file":file,
            "mode":{"enum":["speech","chunks"],"default":"speech"},
            "threshold":{"type":"number","minimum":0,"maximum":1,"default":0.5,"description":"Speech onset probability."},
            "neg_threshold":{"type":"number","minimum":0,"maximum":1,"description":"End below this probability. Defaults to threshold minus 0.15, floored at zero. At most threshold."},
            "min_speech_duration":{"type":"number","minimum":0,"maximum":60,"default":0.1},
            "min_silence_duration":{"type":"number","minimum":0,"maximum":60,"default":0.1},
            "merge_gap":{"type":"number","minimum":0,"maximum":10,"default":0.7},
            "pad":{"type":"number","minimum":0,"maximum":10,"default":0.2},
            "max_duration":{"type":"number","minimum":1,"maximum":300,"default":30,"description":"Chunk duration in seconds. Leave at least 0.5 seconds beyond both twice pad and merge_gap."},
            "probabilities":{"type":"boolean","description":"Also include frame probabilities. Large traces use probabilities_file in reference mode."},
            "clips":{"type":"boolean","description":"Return 16 kHz mono WAV clips for the selected regions."},
            "offset":{"type":"integer","minimum":0,"default":0,"description":"First timestamp index. At most 4096 per page."},
            "clip_offset":{"type":"integer","minimum":0,"description":"Absolute index of the first clip to include on this page. Defaults to offset."},
            "clip_limit":{"type":"integer","minimum":1,"maximum":32,"default":32}
        }),
        &["file"],
    );
    inference(
        "separate_audio",
        "Separate a recording into WAV stems with Demucs. Omit stems for all sources. Choose stems to extract only those parts, or two_stems to also return the sum of the rest. htdemucs and htdemucs_ft offer drums, bass, other and vocals. htdemucs_6s adds guitar and piano.",
        json!({"file":file,
            "stems":{"type":"array","items":text,"minItems":1,"uniqueItems":true},
            "two_stems":{"type":"string","description":"One stem name, e.g. vocals. Returns vocals and no_vocals."},
            "segment":{"type":"number","minimum":0.25,"description":"Seconds per segment up to the model limit (7.8 seconds by default)."},
            "overlap":{"type":"number","minimum":0,"maximum":0.9,"default":0.25},
            "shifts":{"type":"integer","minimum":0,"maximum":10,"default":0,"description":"Number of time shifts to average. Each shift costs another pass."},
            "split":{"type":"boolean","default":true,"description":"Turn off only for input that fits a single segment."},
            "pcm16":{"type":"boolean","default":false,"description":"Halve file size with 16-bit PCM instead of float32."},
            "clip_mode":{"enum":["rescale","clamp","none"],"default":"rescale","description":"Clipping policy for 16-bit PCM."}}),
        &["file"],
    );
    inference(
        "isolate_audio",
        "Extract the voice or background from audio. Request json for both tracks and timing information.",
        json!({"file":file,"output":{"enum":["voice","background"]},
            "output_sample_rate":{"type":"integer","description":"1000–384000 Hz or zero for original input rate. Defaults to 48000."},
            "response_format":{"enum":["wav","wav16","json","pcm"]},
            "chunk_seconds":{"type":"number","exclusiveMinimum":0,"maximum":60,"description":"Offline window size."},
            "overlap_seconds":{"type":"number","minimum":0,"maximum":60,"description":"Offline window overlap."},
            "offline_passes":{"type":"integer","minimum":1,"maximum":16},
            "lookahead_frames":{"type":"integer","minimum":0,"description":"Realtime model. See isolation.lookahead_choices on the loaded model."},
            "block_frames":{"type":"integer","minimum":1,"maximum":1024},
            "cache_frames":{"type":"integer","minimum":1,"maximum":6000},
            "window_frames":{"type":"integer","minimum":0,"maximum":6000,"description":"Realtime windows. Use 0 to disable."},
            "crossfade_frames":{"type":"integer","minimum":1,"maximum":6000,"description":"Shorter than window_frames."}
        }),
        &["file"],
    );
    inference(
        "segment",
        "Find all matching objects with SAM 3 from an image and a short phrase, e.g. red cat. JSON returns pixel boxes [left, top, right, bottom], scores and one PNG per object. Use png for a combined mask or cutout for the objects on transparent pixels.",
        json!({"image":picture,"prompt":text,"threshold":{"type":"number","minimum":0,"maximum":1,"default":0.5},
                "mask_threshold":{"type":"number","minimum":0,"maximum":1,"default":0.5},"max_masks":{"type":"integer","minimum":1,"maximum":100},
                "response_format":{"enum":["json","png","cutout","boxes"]}}),
        &["image", "prompt"],
    );
    inference(
        "depth",
        "Estimate metric depth from an image or video. Use png or png16 for images, mp4 for video preview, json for measurements, or f32 for raw values.",
        json!({"file":file,"kind":{"enum":["image","video"],"default":"image"},"response_format":{"enum":["png","png16","json","mp4","f32"]},"focal_px":number,"include_depth":flag}),
        &["file"],
    );
    #[cfg(feature = "media")]
    inference(
        "world",
        "Turn a 2:1 panorama into a textured 3D scene. Use a Depth Pro model for twelve-view reconstruction, or omit model and supply a matching radial f32 depth_map. Download viewer as HTML and open locally.",
        json!({"image":picture,"depth_map":file,"sky_mask":picture,"foreground_masks":{"type":"array","items":picture,"maxItems":8},
        "mesh_stride":{"type":"integer","minimum":1,"maximum":64,"default":2},"max_depth_jump":{"type":"number","minimum":0},"backdrop":flag,"response_format":{"enum":["glb","ply","viewer","f32"]}}),
        &["image"],
    );
    inference(
        "ocr",
        "Read text from an image. JSON includes boxes and confidence. Markdown requires LayoutNet.",
        json!({"file":picture,"response_format":{"enum":["json","text","markdown"]},"dpi":int}),
        &["file"],
    );
    inference(
        "generate_video",
        "Start a video job. Use data URLs for inline media. Joi requires first_frame (portrait), accepts audio_input (speech) or seconds (silent clip), and takes an optional motion prompt. Omit other settings for Joi. LongCat avatar requires prompt and audio_input, optionally first_frame. Use 4n+1 frames (5 to 93) and 8 steps. For MAGI-2-preview use prompt, optional first_frame or image references, seconds, size and optional refine size. Poll oxinfer_video_jobs with the returned id.",
        json!({"prompt":text,"seconds":{"type":"number","minimum":0.1,"maximum":60},"frames":{"type":"integer","minimum":1,"maximum":1441},
            "size":{"type":"string","description":"WIDTHxHEIGHT in multiples of 32, e.g. 1024x576."},
            "steps":{"type":"integer","minimum":2,"maximum":200},"seed":{"type":["integer","string"],"description":"Unsigned 64-bit integer. Reuse seed_str from a video job. Omit for Joi."},"first_frame":text,"last_frame":text,"references":refs,
            "segments":{"type":"integer","minimum":1,"description":"LongCat avatar clips. Each additional clip adds frames minus 13."},
            "audio_input":{"type":"string","description":media("Audio data URL for Joi or LongCat speech or the LTX soundtrack.", "Audio file ID or data URL for Joi or LongCat speech or the LTX soundtrack.")},
            "video_input":{"type":"string","description":media("LTX retake source video data URL. Requires retake_end.", "LTX retake source video file ID or data URL. Requires retake_end.")},
            "retake_start":{"type":"number","minimum":0,"description":"LTX retake start in seconds. Defaults to 0."},
            "retake_end":{"type":"number","exclusiveMinimum":0,"description":"LTX retake end in seconds."},
            "regenerate_video":flag, "regenerate_audio":flag,
            "video_conditioning":{"type":["string","object","array"],"description":media("LTX IC-LoRA reference video data URLs or {url,strength} objects.", "LTX IC-LoRA reference video IDs, data URLs or {url,strength} objects.")},
            "conditioning_attention_mask":text,"dubit":text,
            "negative_prompt":text,"refine":{"type":"string","description":"MAGI-2-preview second-stage WIDTHxHEIGHT, e.g. 1920x1088."},
            "refiner_steps":{"type":"integer","minimum":1,"maximum":200},
            "response_format":{"enum":["mp4","webm","avi"]}}),
        &[],
    );
    out.push(tool(
        "oxinfer_voices",
        "List voices for a served speech model.",
        json!({"model":text}),
        &["model"],
        true,
    ));
    let mut page = json!({"order":{"enum":["asc","desc"]},"after":text,"limit":{"type":"integer","minimum":1,"maximum":100}});
    let video_id = json!({"type":"string","pattern":"^video_[a-zA-Z0-9_-]+$"});
    let response_id = json!({"type":"string","pattern":"^resp_[a-zA-Z0-9_-]+$"});
    if has_files {
        out.push(tool("oxinfer_media_jobs","List your recent background media jobs, newest first. Use oxinfer_media_job for one result. Only jobs submitted here are listed.",json!({
            "endpoint":{"type":"string","description":"Optional API path, e.g. /v1/images/world."},
            "model":{"type":"string","description":"Exact model ID at submission, case sensitive."},
            "after":{"type":"string","description":"Pass the previous page's last_id when has_more is true."},
            "status":{"enum":["queued","in_progress","completed","failed","cancelled"]},
            "callback_status":{"enum":["pending","delivered","failed"],"description":"Filter by notification delivery, independently of job status."},
            "limit":{"type":"integer","minimum":1,"maximum":64}
        }), &[],true));
        for (name, desc, read_only) in [
            (
                "oxinfer_media_job",
                "Read a background media job by ID. On completion result contains metadata and temporary file IDs with signed download URLs.",
                true,
            ),
            (
                "oxinfer_cancel_media_job",
                "Stop a background media job under the same credentials.",
                false,
            ),
            (
                "oxinfer_delete_media_job",
                "Remove a finished media job record. Its temporary files have independent lifetimes.",
                false,
            ),
        ] {
            out.push(tool(
                name,
                desc,
                json!({"id":{"type":"string","pattern":"^job_[a-f0-9]{32}$"}}),
                &["id"],
                read_only,
            ));
        }
    }
    page["id"] = video_id.clone();
    page["action"] = json!({"enum":["list","get","content"]});
    page["variant"] = json!({"enum":["video","audio","thumbnail"]});
    if has_files {
        page["file_mode"] = file_mode;
    }
    out.push(tool(
        "oxinfer_video_jobs",
        media("List jobs, get a job by id, or fetch completed content by id and variant.", "List jobs, get a job by id, or fetch completed content by id and variant. Use file_mode=reference with action=content to fetch a signed link."),
        page.clone(),
        &["action"],
        true,
    ));
    page.as_object_mut().unwrap().remove("variant");
    page.as_object_mut().unwrap().remove("file_mode");
    page["action"] = json!({"enum":["get","input_items"],"default":"get"});
    page["id"] = response_id.clone();
    out.push(tool(
        "oxinfer_stored_response",
        "Read a stored OpenAI Response or page through its input_items using the same credentials.",
        page,
        &["id"],
        true,
    ));
    for (name, desc, id) in [
        ("oxinfer_cancel_video", "Stop a running video job.", &video_id),
        (
            "oxinfer_delete_video",
            "Cancel and permanently remove a video job and its content.",
            &video_id,
        ),
        (
            "oxinfer_cancel_response",
            "Cancel a background response under the same credentials. The response remains available for retrieval.",
            &response_id,
        ),
        (
            "oxinfer_delete_response",
            "Permanently delete a stored OpenAI Response.",
            &response_id,
        ),
    ] {
        out.push(tool(name, desc, json!({"id":id}), &["id"], false));
    }
    out
}

// Only these relative routes can be called. Options are request body fields,
// never HTTP headers, paths or query fragments.
pub(super) const INFERENCE_ROUTES: &[(&str, &str)] = &[
    ("chat", "/v1/chat/completions"),
    ("complete", "/v1/completions"),
    ("responses", "/v1/responses"),
    ("messages", "/v1/messages"),
    ("count_tokens", "/v1/messages/count_tokens"),
    ("tokenize", "/v1/tokenize"),
    ("detokenize", "/v1/detokenize"),
    ("embeddings", "/v1/embeddings"),
    ("rerank", "/v1/rerank"),
    ("decide", "/v1/decide"),
    ("cua_act", "/v1/cua/act"),
    ("systemone", "/v1/systemone"),
    ("perturbations", "/v1/perturbations"),
    ("generate_image", "/v1/images/generations"),
    ("edit_image", "/v1/images/edits"),
    ("detect_language", "/v1/audio/languages"),
    ("answer_audio", "/v1/audio/answers"),
    ("transcribe", "/v1/audio/transcriptions"),
    ("translate", "/v1/audio/translations"),
    ("speech", "/v1/audio/speech"),
    ("isolate_audio", "/v1/audio/isolations"),
    ("detect_speech", "/v1/audio/segments"),
    ("separate_audio", "/v1/audio/separations"),
    ("depth", "/v1/images/depth"),
    #[cfg(feature = "media")]
    ("world", "/v1/images/world"),
    ("segment", "/v1/images/segment"),
    ("ocr", "/v1/ocr"),
    ("generate_video", "/v1/videos"),
];

fn inference_path(name: &str) -> Option<&'static str> {
    INFERENCE_ROUTES.iter().find_map(|&(tool, path)| (tool == name).then_some(path))
}

fn body(name: &str, args: &Value) -> Result<Value, String> {
    let mut fields = args.as_object().ok_or("expected an object")?.clone();
    if let Some(params) = fields.remove("params") {
        let Value::Object(extra) = params else {
            return Err("params must be an object".into());
        };
        for (k, v) in extra {
            if fields.contains_key(&k) {
                return Err(format!("field {k} also supplied in params"));
            }
            fields.insert(k, v);
        }
    }
    for k in ["headers", "authorization", "path", "method"] {
        if fields.contains_key(k) {
            return Err(format!("{k} is not an inference parameter"));
        }
    }
    if fields.get("stream").is_some_and(|v| v != false) || fields.contains_key("stream_format") {
        return Err("MCP tools return complete results. Omit stream and stream_format.".into());
    }
    if !(name == "world" && fields.contains_key("depth_map")) && fields.get("model").and_then(Value::as_str).is_none_or(str::is_empty) {
        return Err("model is required".into());
    }
    if name == "chat" {
        if let Some(prompt) = fields.remove("prompt") {
            if !prompt.is_string() || fields.contains_key("messages") {
                return Err("supply exactly one of a text prompt or messages".into());
            }
            fields.insert("messages".into(), json!([{"role":"user","content":prompt}]));
        }
        let system = fields.remove("system");
        let messages = fields
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .filter(|m| !m.is_empty())
            .ok_or("supply prompt or a nonempty messages array")?;
        if let Some(system) = system {
            messages.insert(0, json!({"role":"system","content":system}));
        }
    }
    if name == "count_tokens" && fields.contains_key("input") == fields.contains_key("messages") {
        return Err("supply either input or messages".into());
    }
    if name == "count_tokens" && fields.contains_key("messages") && fields.contains_key("previous_response_id") {
        return Err("previous_response_id requires Responses input".into());
    }
    // The native speech endpoint streams raw PCM. WAV is a complete response.
    if name == "speech" && fields.get("response_format").is_some_and(|v| v != "wav") {
        return Err("speech output must be wav".into());
    }
    Ok(Value::Object(fields))
}

fn inference(ctx: &Context<'_>, name: &str, mut path: &str, args: &Value) -> Result<Value, String> {
    let mut data = body(name, args)?;
    super::images::resolve(ctx, name, &mut data)?;
    let keep_image =
        matches!(name, "generate_image" | "edit_image") && data.as_object_mut().unwrap().remove("keep_image").is_none_or(|v| v == true);
    if name == "count_tokens" && data.get("input").is_some() {
        path = "/v1/responses/input_tokens";
    }
    if name == "depth" {
        match data.as_object_mut().unwrap().remove("kind") {
            None => {}
            Some(s) if s == "video" => path = "/v1/videos/depth",
            Some(s) if s == "image" => {}
            _ => return Err("depth kind must be image or video".into()),
        }
    }
    let reference = data["file_mode"] == "reference";
    let res = if name == "chat" && (data.get("profile").is_some() || data.get("profile_session").is_some()) {
        super::profiles::chat(ctx, path, data)?
    } else if matches!(name, "edit_image" | "transcribe" | "translate" | "detect_language" | "answer_audio") {
        let boundary = ctx.api.new_id("oxinfer_mcp_");
        let bytes = form(&data, &boundary, name == "edit_image")?;
        let ct = format!("multipart/form-data; boundary={boundary}");
        ctx.request_bytes("POST", path, &ct, bytes)
    } else {
        ctx.request("POST", path, &data)
    };
    Ok(result(ctx, name, path, res, keep_image, reference))
}

/// Generate multipart headers ourselves, including filenames and extensions.
/// No client string is interpolated into a header without validation.
fn form(data: &Value, boundary: &str, edit: bool) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let delimiter = format!("--{boundary}");
    let mut files = 0;
    for (key, value) in data.as_object().ok_or("expected form fields")? {
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'[' | b']')) {
            return Err(format!("invalid form field {key:?}"));
        }
        let file = if edit {
            matches!(key.as_str(), "image" | "mask" | "control_image")
        } else {
            key == "file"
        };
        if !file
            && matches!(
                key.as_str(),
                "image[]" | "images[]" | "file" | "image" | "mask" | "control_image" | "control_image[]"
            )
        {
            return Err("use image and mask for edits, file for audio".into());
        }
        let repeat = file || key.starts_with("timestamp_granularities");
        let parts = if repeat { value.as_array().map(Vec::as_slice) } else { None }.unwrap_or_else(|| std::slice::from_ref(value));
        for part in parts {
            if part.is_null() {
                continue;
            }
            let mut header = format!("{delimiter}\r\nContent-Disposition: form-data; name=\"{key}\"");
            let bytes = if file {
                let s = part.as_str().ok_or_else(|| format!("{key} must be a file_id or base64"))?;
                if matches!(key.as_str(), "file" | "image") {
                    files += 1;
                }
                if s.starts_with("file-") {
                    if super::super::files::node_of(s).is_none() {
                        return Err(format!("invalid file_id for {key}"));
                    }
                    // A reference is a text part. A filename would make it an inline upload.
                    s.as_bytes().to_vec()
                } else {
                    let (mime, encoded) = if let Some(d) = s.strip_prefix("data:") {
                        let (m, b) = d.split_once(";base64,").ok_or("expected a base64 data URL")?;
                        (Some(m), b)
                    } else {
                        (None, s)
                    };
                    let bytes = crate::b64::decode(encoded)
                        .filter(|b| !b.is_empty())
                        .ok_or_else(|| format!("invalid or empty base64 for {key}"))?;
                    let ext = super::super::media::extension(&bytes, mime, None);
                    write!(header, "; filename=\"upload.{ext}\"").unwrap();
                    bytes
                }
            } else {
                match part {
                    Value::String(s) => s.as_bytes().to_vec(),
                    // Preserve adapter arrays and SDXL integer pairs as one JSON field.
                    Value::Array(_)
                        if matches!(key.as_str(), "temperatures" | "suppress_tokens")
                            || edit && (key == "loras" || super::super::media::SIZE_KEYS.contains(&key.as_str())) =>
                    {
                        part.to_string().into_bytes()
                    }
                    Value::Array(items) => items
                        .iter()
                        .map(|v| v.as_str().map(str::to_owned).unwrap_or_else(|| v.to_string()))
                        .collect::<Vec<_>>()
                        .join(",")
                        .into_bytes(),
                    _ => part.to_string().into_bytes(),
                }
            };
            if bytes.windows(delimiter.len()).any(|s| s == delimiter.as_bytes()) {
                return Err("upload boundary collision, retry the request".into());
            }
            out.extend_from_slice(header.as_bytes());
            out.extend_from_slice(b"\r\n\r\n");
            out.extend_from_slice(&bytes);
            out.extend_from_slice(b"\r\n");
        }
    }
    if files == 0 {
        return Err(if edit { "image is required" } else { "file is required" }.into());
    }
    out.extend_from_slice(format!("{delimiter}--\r\n").as_bytes());
    Ok(out)
}

// Path segments are opaque server-issued IDs. Cursors and model names may
// contain punctuation, so always encode them as individual query values.
fn id<'a>(args: &'a Value, prefix: &str) -> Result<&'a str, String> {
    args["id"]
        .as_str()
        .filter(|s| {
            s.starts_with(prefix) && s.len() > prefix.len() && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        })
        .ok_or_else(|| format!("expected a {prefix}… id"))
}

pub(super) fn query(mut path: String, args: &Value, keys: &[&str]) -> Result<String, String> {
    let mut sep = '?';
    for key in keys {
        let Some(v) = args.get(*key) else { continue };
        let value = match v {
            Value::String(s) => s.clone(),
            Value::Number(n) if *key == "limit" && n.is_u64() => n.to_string(),
            _ => return Err(format!("invalid {key}")),
        };
        write!(path, "{sep}{key}=").unwrap();
        for b in value.bytes() {
            if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
                path.push(char::from(b));
            } else {
                write!(path, "%{b:02X}").unwrap();
            }
        }
        sep = '&';
    }
    Ok(path)
}

fn lookup(name: &str, args: &Value) -> Result<(&'static str, String), String> {
    let page = |path| query(path, args, &["after", "order", "limit"]);
    let video = || id(args, "video_");
    let job = || id(args, "job_");
    let response = || id(args, "resp_");
    let path = match name {
        "voices" => query("/v1/audio/voices".into(), args, &["model"])?,
        "video_jobs" if args["action"] != "content" && args.get("file_mode").is_some() => {
            return Err("file_mode requires action=content".into());
        }
        "video_jobs" => match args["action"].as_str() {
            Some("list") => page("/v1/videos".into())?,
            Some("get") => format!("/v1/videos/{}", video()?),
            Some("content") => query(format!("/v1/videos/{}/content", video()?), args, &["variant", "file_mode"])?,
            _ => return Err("video action must be list, get or content".into()),
        },
        "media_jobs" => query(
            "/v1/jobs".into(),
            args,
            &["endpoint", "model", "status", "callback_status", "after", "limit"],
        )?,
        "media_job" => format!("/v1/jobs/{}", job()?),
        "cancel_media_job" => return Ok(("POST", format!("/v1/jobs/{}/cancel", job()?))),
        "delete_media_job" => return Ok(("DELETE", format!("/v1/jobs/{}", job()?))),
        "stored_response" => {
            let path = format!("/v1/responses/{}", response()?);
            match args.get("action") {
                None => path,
                Some(v) if v == "get" => path,
                Some(v) if v == "input_items" => page(format!("{path}/input_items"))?,
                _ => return Err("stored response action must be get or input_items".into()),
            }
        }
        "cancel_response" => return Ok(("POST", format!("/v1/responses/{}/cancel", response()?))),
        "delete_response" => return Ok(("DELETE", format!("/v1/responses/{}", response()?))),
        "cancel_video" => return Ok(("POST", format!("/v1/videos/{}/cancel", video()?))),
        "delete_video" => return Ok(("DELETE", format!("/v1/videos/{}", video()?))),
        _ => return Err("unknown action".into()),
    };
    Ok(("GET", path))
}

pub(super) fn call(ctx: &Context<'_>, name: &str, args: &Value) -> Option<Value> {
    let name = name.strip_prefix("oxinfer_")?;
    let answer = if let Some(path) = inference_path(name) {
        inference(ctx, name, path, args)
    } else if matches!(
        name,
        "voices"
            | "video_jobs"
            | "media_jobs"
            | "media_job"
            | "cancel_media_job"
            | "delete_media_job"
            | "stored_response"
            | "cancel_response"
            | "delete_response"
            | "cancel_video"
            | "delete_video"
    ) {
        lookup(name, args).map(|(method, path)| {
            result(
                ctx,
                name,
                &path,
                ctx.request(method, &path, &Value::Null),
                false,
                args["file_mode"] == "reference",
            )
        })
    } else {
        return None;
    };
    Some(answer.unwrap_or_else(failure))
}

// Image and audio blocks are directly displayable by MCP clients. Other
// binary content (including a video or raw depth map) is an inline resource.
// Its URI labels the result and never points to a server-side file.
fn media(path: &str, mime: &str, data: Value) -> Value {
    if mime.starts_with("image/") || mime.starts_with("audio/") {
        let mut block = json!({"type":if mime.starts_with("image/") {"image"}else{"audio"},"mimeType":mime});
        block["data"] = data;
        block
    } else {
        let mut block = json!({"type":"resource","resource":{"uri":format!("oxinfer://inference{path}"),"mimeType":mime}});
        block["resource"]["blob"] = data;
        block
    }
}

/// Keep native metadata, timing, transcripts and usage. Move each large
/// base64 string into a content block instead of duplicating it in text.
fn attachments(name: &str, path: &str, mut value: Value) -> Value {
    let mut blocks = Vec::new();
    let mut take = |item: &mut Value, key: &str, mime: &str| {
        let Some(slot) = item.get_mut(key).filter(|v| v.is_string()) else {
            return;
        };
        let mut data = slot.take();
        if let Value::String(s) = &mut data
            && s.starts_with("data:image/png;base64,")
        {
            s.drain(.."data:image/png;base64,".len());
        }
        *slot = json!({"content_index":blocks.len()+1});
        blocks.push(media(path, mime, data));
    };
    match name {
        "generate_image" | "edit_image" | "speech" => {
            if let Some(items) = value.get_mut("data").and_then(Value::as_array_mut) {
                for item in items {
                    if name == "speech" {
                        take(item, "audio", "audio/wav");
                    } else {
                        take(item, "b64_json", "image/png");
                        take(item, "url", "image/png");
                    }
                }
            }
        }
        "chat" => {
            if let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut) {
                for choice in choices {
                    if let Some(audio) = choice.pointer_mut("/message/audio") {
                        let mime = if audio["format"] == "pcm16" { "audio/pcm" } else { "audio/wav" };
                        take(audio, "data", mime);
                    }
                }
            }
        }
        "segment" => {
            if let Some(items) = value.get_mut("instances").and_then(Value::as_array_mut) {
                for item in items {
                    take(item, "mask", "image/png");
                }
            }
        }
        "depth" => {
            take(&mut value, "png", "image/png");
            take(&mut value, "png16", "image/png");
            take(&mut value, "depth", "application/octet-stream");
        }
        "detect_speech" | "separate_audio" => {
            let data = if name == "detect_speech" { "segments" } else { "data" };
            if let Some(items) = value.get_mut(data).and_then(Value::as_array_mut) {
                for item in items {
                    take(item, "b64_json", "audio/wav");
                }
            }
        }
        "isolate_audio" => {
            take(&mut value, "voice", "audio/wav");
            take(&mut value, "background", "audio/wav");
        }
        _ => {}
    }
    let mut result = success(value);
    result["content"].as_array_mut().unwrap().extend(blocks);
    result
}

fn result(ctx: &Context<'_>, name: &str, path: &str, response: ApiResponse, keep_image: bool, reference: bool) -> Value {
    if !(200..300).contains(&response.status) {
        return ctx.result(response);
    }
    let ct = response.content_type.split(';').next().unwrap_or_default().trim();
    if name == "cua_act" {
        let mut result = ctx.result(response);
        if result["structuredContent"]["status"] == "error" {
            result["isError"] = json!(true);
        }
        return result;
    }
    if reference {
        // File descriptors are already native JSON. In particular, leave
        // signed links as metadata and never turn them into base64 blocks.
        return if ct == "application/json" {
            ctx.result(response)
        } else {
            failure("Expected a file reference, but the server returned inline media")
        };
    }
    if super::super::world::extension(ct).is_some()
        || ct.starts_with("image/")
        || ct.starts_with("audio/")
        || ct.starts_with("video/")
        || ct == "application/octet-stream"
    {
        let mut result = json!({"content":[],"isError":false});
        result["content"] = Value::Array(vec![media(path, ct, Value::String(crate::b64::encode(&response.body)))]);
        return result;
    }
    if ct == "application/json"
        && matches!(
            name,
            "generate_image"
                | "edit_image"
                | "speech"
                | "chat"
                | "isolate_audio"
                | "detect_speech"
                | "separate_audio"
                | "depth"
                | "segment"
        )
        && let Ok(mut value) = serde_json::from_slice(&response.body)
    {
        if keep_image {
            super::images::remember(ctx, &mut value);
        }
        return attachments(name, path, value);
    }
    ctx.result(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{ApiRequest, media::multipart};

    #[test]
    fn chat_shorthand_and_native_fields() {
        let r = body(
            "chat",
            &json!({"model":"m","prompt":"Hello","system":"Be concise.","params":{"top_p":0.9},"response_format":{"type":"json_object"}}),
        )
        .unwrap();
        assert_eq!(
            r["messages"],
            json!([{"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}])
        );
        assert_eq!(r["response_format"]["type"], "json_object");
        assert_eq!(r["top_p"], 0.9);
        for field in ["params", "system", "prompt"] {
            assert!(r.get(field).is_none());
        }
        let request = json!({"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}],"tools":[{"type":"function"}]});
        assert_eq!(body("chat", &request).unwrap(), request);
        for bad in [
            json!({"stream":true}),
            json!({"stream_format":"sse"}),
            json!({"headers":{}}),
            json!({"model":"other"}),
            json!({"messages":[]}),
        ] {
            assert!(body("chat", &json!({"model":"m","prompt":"a","params":bad})).is_err());
        }
        assert!(body("speech", &json!({"model":"m","input":"hello","params":{"response_format":"pcm"}})).is_err());
    }

    #[test]
    fn uploads_round_trip_through_the_server_parser() {
        let input = json!({"model":"m","prompt":"Hello\r\nworld","image":["data:image/png;base64,AQID","BAU="],"mask":"Bg==","steps":3});
        let bytes = form(&input, "B4", true).unwrap();
        let content_type = Some("multipart/form-data; boundary=B4");
        let p = multipart(content_type, &bytes).unwrap();
        let images = p.iter().filter(|p| p.name == "image").collect::<Vec<_>>();
        assert_eq!(images.len(), 2);
        assert_eq!(images[0].filename.as_deref(), Some("upload.png"));
        assert_eq!(images[0].data.as_ref(), [1, 2, 3]);
        assert_eq!(images[1].data.as_ref(), [4, 5]);
        assert_eq!(p.iter().find(|p| p.name == "mask").unwrap().data.as_ref(), [6]);
        assert_eq!(p.iter().find(|p| p.name == "prompt").unwrap().data.as_ref(), b"Hello\r\nworld");
        let bytes = form(
            &json!({"file":["AQ==","Ag=="],"timestamp_granularities":["segment","word"]}),
            "B4",
            false,
        )
        .unwrap();
        let p = multipart(content_type, &bytes).unwrap();
        assert_eq!(p.iter().filter(|p| p.name == "file").count(), 2);
        assert!(p.iter().any(|p| p.name == "timestamp_granularities" && p.data.as_ref() == b"word"));
        for args in [
            json!({"file":"file:///tmp/no"}),
            json!({"file":"AQ==","prompt":"\r\n--B4\r\n"}),
            json!({"file":"AQ==","hello\"\r\n":"header"}),
        ] {
            assert!(form(&args, "B4", false).is_err());
        }
    }

    #[test]
    fn image_loras_keep_order_and_scales_in_json_and_multipart() {
        for files in [false, true] {
            let tools = tools(files, false);
            for name in ["oxinfer_generate_image", "oxinfer_edit_image"] {
                let schema = &tools.iter().find(|t| t["name"] == name).unwrap()["inputSchema"]["properties"]["loras"];
                assert_eq!(schema["maxItems"], 8);
                assert_eq!(schema["items"]["required"], json!(["id"]));
                assert_eq!(schema["items"]["properties"]["scale"]["default"], 1);
            }
        }
        let stack = json!([{"id":"ink","scale":0.75},{"id":"lighting","scale":-0.5},{"id":"wash"}]);
        let mut input = json!({"model":"sd","prompt":"lake","loras":stack});
        assert_eq!(body("generate_image", &input).unwrap()["loras"], stack);
        input["image"] = json!("AQID");
        input["control_scale"] = json!([0.5, 0.75]);
        for selection in [stack, json!([])] {
            input["loras"] = selection.clone();
            let bytes = form(&body("edit_image", &input).unwrap(), "B4", true).unwrap();
            let parts = multipart(Some("multipart/form-data; boundary=B4"), &bytes).unwrap();
            let mut adapters = parts.iter().filter(|p| p.name == "loras");
            let field = adapters.next().unwrap();
            assert!(field.filename.is_none() && adapters.next().is_none());
            assert_eq!(serde_json::from_slice::<Value>(&field.data).unwrap(), selection);
            assert_eq!(parts.iter().find(|p| p.name == "control_scale").unwrap().text(), "0.5,0.75");
        }
    }

    #[test]
    fn multipart_references_stay_text_and_can_mix_with_inline_uploads() {
        let id = format!("file-{}_{}", "1".repeat(32), "a".repeat(32));
        let content_type = Some("multipart/form-data; boundary=B4");
        let input = json!({"image":[id,"AQ=="],"mask":id,"control_image":id,"file_mode":"reference"});
        let bytes = form(&input, "B4", true).unwrap();
        let parts = multipart(content_type, &bytes).unwrap();
        for key in ["image", "mask", "control_image"] {
            let p = parts.iter().find(|p| p.name == key).unwrap();
            assert!(p.filename.is_none());
            assert_eq!(p.data.as_ref(), id.as_bytes());
        }
        assert_eq!(parts.iter().filter(|p| p.name == "image").nth(1).unwrap().data.as_ref(), [1]);
        assert_eq!(parts.iter().find(|p| p.name == "file_mode").unwrap().text(), "reference");
        let bytes = form(&json!({"file":["AQ==",id]}), "B4", false).unwrap();
        let parts = multipart(content_type, &bytes).unwrap();
        assert!(parts[0].filename.is_some() && parts[1].filename.is_none());
        assert_eq!(parts[1].text(), id);
        assert!(form(&json!({"file":format!("{id}/content")}), "B4", false).is_err());
        assert!(form(&json!({"control_image":id}), "B4", true).is_err());
    }

    #[test]
    fn identifiers_cannot_change_the_route() {
        let ask = json!({"id":"video_1","action":"content","variant":"audio","file_mode":"reference"});
        assert_eq!(
            lookup("video_jobs", &ask).unwrap(),
            ("GET", "/v1/videos/video_1/content?variant=audio&file_mode=reference".to_owned())
        );
        assert!(lookup("video_jobs", &json!({"action":"list","file_mode":"reference"})).is_err());
        for bad in ["video_a?x", "video_x/content", "video_%2f", "video_..", "resp_1", "video_"] {
            assert!(lookup("delete_video", &json!({"id":bad})).is_err());
        }
        let (method, url) = lookup("voices", &json!({"model":"org/m+1 &a=b"})).unwrap();
        let r = ApiRequest::new(method, &url, None, Vec::new());
        assert_eq!(r.query_param("model").unwrap(), "org/m+1 &a=b");
        assert_eq!(r.query_param("a"), None);
        assert_eq!(
            lookup("video_jobs", &json!({"id":"video_1","action":"content","variant":"thumbnail"})).unwrap(),
            ("GET", "/v1/videos/video_1/content?variant=thumbnail".to_string())
        );
        assert_eq!(
            lookup("cancel_response", &json!({"id":"resp_x"})).unwrap(),
            ("POST", "/v1/responses/resp_x/cancel".to_string())
        );
        assert!(lookup("cancel_response", &json!({"id":"resp_x/other"})).is_err());
        assert_eq!(
            lookup("stored_response", &json!({"id":"resp_x","action":"input_items","limit":3})).unwrap(),
            ("GET", "/v1/responses/resp_x/input_items?limit=3".to_string())
        );
    }

    #[test]
    fn binary_results_are_inline_and_json_metadata_survives() {
        let r = attachments(
            "generate_image",
            "/v1/images/generations",
            json!({"created":12,"data":[{"b64_json":"YWJj"},{"url":"data:image/png;base64,YQ=="}]}),
        );
        assert_eq!(r["structuredContent"]["created"], 12);
        assert_eq!(r["content"][1], json!({"type":"image","mimeType":"image/png","data":"YWJj"}));
        assert_eq!(r["content"][2]["data"], "YQ==");
        assert!(!r["content"][0]["text"].as_str().unwrap().contains("YWJj"));
        let r = attachments("speech", "/v1/audio/speech", json!({"data":[{"audio":"AQI=","duration":0.4}]}));
        assert_eq!(r["content"][1]["type"], "audio");
        assert_eq!(r["structuredContent"]["data"][0]["duration"], 0.4);
        let r = media("/v1/videos/video_1/content", "video/mp4", json!("YWJj"));
        assert_eq!(r["resource"]["blob"], "YWJj");
        assert_eq!(r["resource"]["mimeType"], "video/mp4");
    }
}
