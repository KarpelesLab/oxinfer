//! Janus uses its image pipeline's language model for text and vision chat.
use super::{
    Api, ApiError, ApiResult, ChatRequest, Choice, Emit, Flow, Kind, Loaded, MediaPart, OnStage, Part, ResponseFormat, Role, StopFilter,
    choice_seed, random_seed,
};
use crate::janus::{ChatOptions, IMAGE_TAG};
use crate::server::{activity, registry::ImageModel};
use crate::video::RgbImage;

// Janus-Pro and JanusFlow train at 4096 positions, including 578 per
// picture (the 24 x 24 SigLIP grid and its opening and closing tags).
const CONTEXT: usize = 4096;

fn bad(reason: &str) -> ApiError {
    ApiError::bad(reason).param("messages")
}

/// Reject unsupported input before starting the SSE response.
pub(super) fn check(req: &ChatRequest) -> ApiResult<()> {
    let p = &req.params;
    if p.max_tokens.is_some_and(|n| n >= CONTEXT) {
        return Err(ApiError::bad("Janus needs room for input within its 4096 tokens").param("max_tokens"));
    }
    if req.profile.is_some() || !req.tools.is_empty() || !matches!(req.response_format, ResponseFormat::Text) || req.think == Some(true) {
        return Err(ApiError::bad(
            "Janus chat takes plain text and images without profiles, tools, structured output or thinking",
        ));
    }
    if p.logprobs.is_some()
        || p.min_p.is_some_and(|p| p > 0.0)
        || p.repetition_penalty.is_some_and(|r| r != 1.0)
        || p.no_repeat_ngram.is_some_and(|n| n != 0)
    {
        return Err(ApiError::bad(
            "Janus chat supports temperature, top_k, top_p and seed without penalties or log probabilities",
        ));
    }
    let mut turns = 0usize;
    let mut pictures = 0;
    let mut bytes = 0;
    for m in &req.messages {
        bytes += m.text.len();
        pictures += m.media.len();
        if bytes > 64 << 10 || pictures > CONTEXT / 578 || turns >= CONTEXT {
            return Err(bad("Janus chat input is too long"));
        }
        if m.text.contains(IMAGE_TAG)
            || m.task.is_some()
            || !m.tool_calls.is_empty()
            || m.media.iter().any(|p| !matches!(p, MediaPart::Image(_)))
        {
            return Err(bad(
                "Janus chat takes text and image_url parts. Image placeholders are inserted automatically",
            ));
        }
        if m.role == Role::System && turns == 0 {
            continue;
        }
        let role = if turns.is_multiple_of(2) { Role::User } else { Role::Assistant };
        if m.role != role || (m.text.trim().is_empty() && m.media.is_empty()) {
            return Err(bad(
                "Janus expects alternating nonempty user and assistant messages after the optional system prompt",
            ));
        }
        turns += 1;
    }
    if turns.is_multiple_of(2) {
        return Err(bad("Janus chat must end with a user message"));
    }
    if !cfg!(feature = "media") && pictures > 0 {
        return Err(bad("Janus image input requires the media feature"));
    }
    Ok(())
}

fn images(api: &Api, req: &ChatRequest) -> ApiResult<Vec<RgbImage>> {
    use crate::server::media::{Fetched, fetch};
    let mut encoded = Vec::new();
    for part in req.messages.iter().flat_map(|m| &m.media) {
        let MediaPart::Image(url) = part else {
            return Err(bad("Janus only accepts images"));
        };
        encoded.push(match fetch(api, url)? {
            Fetched::Bytes(bytes, _) => bytes,
            Fetched::Path(path) => crate::fsx::read(&path).map_err(|_| bad("cannot read image"))?,
        });
    }
    crate::mm::decode_images(&encoded).map_err(|e| bad(&format!("cannot decode Janus image: {e:#}")))
}

pub(super) fn run(api: &Api, req: &ChatRequest, emit: Emit, on: Option<OnStage<'_, '_>>) -> ApiResult<Vec<Choice>> {
    let mut system = Vec::new();
    let mut turns = Vec::new();
    for m in &req.messages {
        if m.role == Role::System {
            system.push(m.text.as_str());
        } else if m.media.is_empty() {
            turns.push(m.text.clone());
        } else {
            let parts: Vec<_> = m
                .parts
                .iter()
                .map(|p| match p {
                    Part::Text(t) => t.as_str(),
                    Part::Image => IMAGE_TAG,
                })
                .collect();
            turns.push(parts.join("\n"));
        }
    }
    let pictures = images(api, req)?;
    let mut lease = api.models.acquire_with(&req.model, Kind::Image, on)?;
    let spec = lease.spec();
    let p = &req.params;
    let seed = p.seed.unwrap_or_else(random_seed);
    let sampling = p.sampling(spec, seed);
    let mut opts = ChatOptions {
        max_tokens: p
            .max_tokens
            .or_else(|| spec.option("max_tokens").and_then(|s| s.parse().ok()))
            .unwrap_or(ChatOptions::default().max_tokens),
        temperature: sampling.temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        seed,
        system_prompt: if system.is_empty() {
            spec.option("system").map(str::to_string)
        } else {
            Some(system.join("\n"))
        },
    };
    if !(1..CONTEXT).contains(&opts.max_tokens) {
        return Err(ApiError::bad("Janus needs room for input within its 4096 tokens").param("max_tokens"));
    }
    let Loaded::Image(model) = lease.model() else { unreachable!() };
    let ImageModel::Janus(j) = model.as_ref() else {
        return Err(ApiError::bad("expected a Janus model").param("model"));
    };
    let mut choices = Vec::new();
    for i in 0..p.n {
        if activity::cancelled() {
            return Err(activity::cancelled_error());
        }
        opts.seed = choice_seed(seed, i);
        let mut filter = StopFilter::new(&p.stop);
        let mut text = String::new();
        let mut gone = false;
        let (prompt, reply) = j
            .chat_history(&turns, &pictures, &opts, CONTEXT, &mut |piece| {
                activity::token();
                let delta = filter.push(piece);
                text.push_str(&delta);
                gone = activity::cancelled() || (!delta.is_empty() && !emit(i, &delta, false, &[]));
                if gone || filter.hit { Flow::Stop } else { Flow::Continue }
            })
            .map_err(|e| {
                if activity::cancelled() {
                    activity::cancelled_error()
                } else {
                    bad(&format!("{e:#}"))
                }
            })?;
        if gone {
            break;
        }
        let rest = filter.finish();
        if !rest.is_empty() {
            text.push_str(&rest);
            emit(i, &rest, false, &[]);
        }
        choices.push(Choice {
            logprobs: None,
            finish: if !filter.hit && reply.len() == opts.max_tokens {
                "length"
            } else {
                "stop"
            },
            stop_sequence: filter.which,
            prompt_tokens: prompt.len(),
            completion_tokens: reply.len(),
            generated_chars: text.chars().count(),
            token_ids: req.return_token_ids.then_some((prompt, reply)),
            cached_tokens: 0,
            reasoning_tokens: 0,
            host: None,
            thinking: String::new(),
            tool_calls: Vec::new(),
            text,
        });
    }
    Ok(choices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{ApiRequest, ApiResponse, ServerOptions};
    use crate::testdir::TestDir;
    use serde_json::{Value, json};
    use std::sync::Arc;

    fn chat(api: &Arc<Api>, body: &Value, status: u16) -> ApiResponse {
        let out = api
            .handle(&ApiRequest::post_json("/v1/chat/completions", &body.to_string()))
            .collect();
        assert_eq!(out.status, status, "{}", String::from_utf8_lossy(&out.body));
        out
    }

    #[test]
    fn native_chat_uses_client_history_and_streams_the_same_answer() {
        let dir = TestDir::new("janus-chat");
        crate::janus::tiny::write_pro_und(&dir).unwrap();
        let opts = format!(
            "keys_dir=none; update_check=0; log=0; learn_dir=none; model=j={},device=cpu",
            dir.path().display()
        );
        let api = Api::new(ServerOptions::from_pairs(&opts).unwrap()).unwrap();
        use crate::advisor::Cap::*;
        assert_eq!(api.models.image_capabilities("j").unwrap(), &[Text, ImageInput, TextToImage]);

        let mut body = json!({
            "model":"j", "return_token_ids":true, "max_completion_tokens":7, "seed":42, "top_p":0.95, "top_k":5, "temperature":0.8,
            "messages":[
                {"role":"system","content":"short"},
                {"role":"user","content":"first"},
                {"role":"assistant","content":"past"},
                {"role":"user","content":"next"}
            ]
        });
        let full: Value = serde_json::from_slice(&chat(&api, &body, 200).body).unwrap();
        // The fixture tokenizes one byte at a time, with EOS at 260.
        let mut expected: Vec<u32> = b"short\n\n<|User|>: first\n\n<|Assistant|>: past"
            .iter()
            .copied()
            .map(u32::from)
            .collect();
        expected.push(260);
        expected.extend(b"<|User|>: next\n\n<|Assistant|>:".iter().copied().map(u32::from));
        assert_eq!(full["prompt_token_ids"], json!(expected));
        let choice = &full["choices"][0];
        assert_eq!(choice["message"]["role"], "assistant");
        let n = choice["token_ids"].as_array().unwrap().len();
        assert!((1..=7).contains(&n));
        assert_eq!(full["usage"]["prompt_tokens"], expected.len());
        assert_eq!(full["usage"]["completion_tokens"], n);
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage":true});
        let stream = chat(&api, &body, 200);
        assert_eq!(stream.content_type, "text/event-stream");
        let raw = std::str::from_utf8(&stream.body).unwrap();
        assert!(raw.ends_with("data: [DONE]\n\n"));
        let chunks: Vec<Value> = raw
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .take_while(|v| *v != "[DONE]")
            .map(|v| serde_json::from_str(v).unwrap())
            .collect();
        let text: String = chunks
            .iter()
            .filter_map(|v| v.pointer("/choices/0/delta/content")?.as_str())
            .collect();
        assert_eq!(choice["message"]["content"], text);
        assert_eq!(chunks.last().unwrap()["usage"], full["usage"]);
        assert_eq!(chunks[chunks.len() - 2]["choices"][0]["finish_reason"], choice["finish_reason"]);

        // The very same load can still generate image codes.
        api.models
            .peek("j", |model| {
                let Loaded::Image(m) = model else { panic!() };
                let ImageModel::Janus(j) = m.as_ref() else { panic!() };
                assert_eq!(j.image_logits("sky", 1.0, &[0]).unwrap().len(), 1);
            })
            .unwrap();

        body["stream"] = json!(false);
        body["messages"] = json!([{"role":"user","content":"x".repeat(CONTEXT)}]);
        chat(&api, &body, 400);
        body["messages"] = json!([{"role":"user","content":"first"}]);
        for (key, val) in [
            ("max_completion_tokens", json!(65536)),
            ("temperature", json!(3)),
            ("top_p", json!(-1)),
            ("logprobs", json!(true)),
        ] {
            let mut invalid = body.clone();
            invalid[key] = val;
            chat(&api, &invalid, 400);
        }
        body["messages"] = json!([{"role":"assistant","content":"first"}]);
        chat(&api, &body, 400);
        body["messages"] = json!([{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,invalid"}}]}]);
        chat(&api, &body, 400);

        #[cfg(feature = "media")]
        {
            let png = crate::png::encode_rgb(3, 2, &[17; 18]);
            let data = format!("data:image/png;base64,{}", crate::b64::encode(&png));
            body["messages"] = json!([
                {"role":"system","content":""},
                {"role":"user","content":[{"type":"text","text":"A"},{"type":"image_url","image_url":{"url":data}},{"type":"text","text":"B"}]},
                {"role":"assistant","content":"old"},
                {"role":"user","content":[{"type":"image_url","image_url":data},{"type":"text","text":"C"}]}
            ]);
            let answer: Value = serde_json::from_slice(&chat(&api, &body, 200).body).unwrap();
            let prompt: Vec<u32> = serde_json::from_value(answer["prompt_token_ids"].clone()).unwrap();
            let grid = [256u32, 258, 258, 258, 258, 257]; // 2x2 patches and tags
            assert_eq!(prompt.windows(grid.len()).filter(|w| *w == grid).count(), 2);
            assert!(prompt.windows(10).any(|w| w == [65, 10, 256, 258, 258, 258, 258, 257, 10, 66]));
        }
    }
}
