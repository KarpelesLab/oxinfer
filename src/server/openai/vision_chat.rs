//! Text and vision chat through a loaded Janus or BAGEL image pipeline.
use super::{
    Api, ApiError, ApiResult, ChatRequest, Choice, Emit, Flow, Kind, Loaded, MediaPart, OnStage, Part, ResponseFormat, Role, StopFilter,
    choice_seed, random_seed,
};
use crate::bagel::{Input, TextOptions};
use crate::janus::{ChatOptions, IMAGE_TAG};
use crate::server::{
    activity,
    registry::{ImageKind, ImageModel},
};
use crate::video::RgbImage;

// Janus uses 578 positions per image (a 24 x 24 grid plus two delimiters).
// BAGEL uses a variable grid. Bound the total before each block is appended.
const CONTEXT: usize = 4096;

fn context(kind: ImageKind) -> usize {
    if kind == ImageKind::Bagel { 8192 } else { CONTEXT }
}

fn too_long(limit: usize) -> ApiError {
    ApiError::bad(format!("leave room for the prompt within {limit} tokens")).param("max_tokens")
}

fn bad(reason: &str) -> ApiError {
    ApiError::bad(reason).param("messages")
}

/// Reject unsupported input before starting the SSE response.
pub(super) fn check(req: &ChatRequest, kind: ImageKind) -> ApiResult<()> {
    let limit = context(kind);
    let p = &req.params;
    if p.max_tokens.is_some_and(|n| n >= limit) {
        return Err(too_long(limit));
    }
    if req.profile.is_some() || !req.tools.is_empty() || !matches!(req.response_format, ResponseFormat::Text) {
        return Err(ApiError::bad(
            "this vision chat model takes text and images without profiles, tools or structured output",
        ));
    }
    if kind == ImageKind::Janus && req.think == Some(true) {
        return Err(ApiError::bad("Janus does not support thinking").param("think"));
    }
    if p.logprobs.is_some()
        || p.min_p.is_some_and(|p| p > 0.0)
        || p.repetition_penalty.is_some_and(|r| r != 1.0)
        || p.no_repeat_ngram.is_some_and(|n| n != 0)
    {
        return Err(ApiError::bad(
            "this vision chat model supports temperature, top_k, top_p and seed without penalties or log probabilities",
        ));
    }
    let max_images = if kind == ImageKind::Janus { CONTEXT / 578 } else { 8 };
    let mut turns = 0usize;
    let mut pictures = 0;
    let mut bytes = 0;
    for m in &req.messages {
        bytes += m.text.len();
        pictures += m.media.len();
        if bytes > 64 << 10 || pictures > max_images || turns >= limit {
            return Err(bad("vision chat input is too long"));
        }
        if (kind == ImageKind::Janus && m.text.contains(IMAGE_TAG))
            || m.task.is_some()
            || !m.tool_calls.is_empty()
            || m.media.iter().any(|p| !matches!(p, MediaPart::Image(_)))
        {
            return Err(bad(
                "vision chat takes text and image_url parts. Image placeholders are inserted automatically",
            ));
        }
        if m.role == Role::System && turns == 0 {
            continue;
        }
        let role = if turns.is_multiple_of(2) { Role::User } else { Role::Assistant };
        if m.role != role || (m.text.trim().is_empty() && m.media.is_empty()) {
            return Err(bad(
                "expected alternating nonempty user and assistant messages after the optional system prompt",
            ));
        }
        turns += 1;
    }
    if turns.is_multiple_of(2) {
        return Err(bad("vision chat must end with a user message"));
    }
    if !cfg!(feature = "media") && pictures > 0 {
        return Err(bad("image input requires the media feature"));
    }
    Ok(())
}

fn images(api: &Api, req: &ChatRequest) -> ApiResult<Vec<RgbImage>> {
    use crate::server::media::{Fetched, fetch};
    let mut encoded = Vec::new();
    for part in req.messages.iter().flat_map(|m| &m.media) {
        let MediaPart::Image(url) = part else {
            return Err(bad("expected an image"));
        };
        encoded.push(match fetch(api, url)? {
            Fetched::Bytes(bytes, _) => bytes,
            Fetched::Path(path) => crate::fsx::read(&path).map_err(|_| bad("cannot read image"))?,
        });
    }
    crate::mm::decode_images(&encoded).map_err(|e| bad(&format!("cannot decode image: {e:#}")))
}

fn bagel_inputs<'a>(req: &'a ChatRequest, system: Option<&'a str>, pictures: &'a [RgbImage]) -> ApiResult<Vec<Input<'a>>> {
    let mut images = pictures.iter();
    let mut inputs = Vec::new();
    if let Some(t) = system.filter(|s| !s.is_empty()) {
        inputs.push(Input::Text(t));
    }
    for m in req.messages.iter().filter(|m| m.role != Role::System) {
        if m.media.is_empty() {
            inputs.push(Input::Text(&m.text));
        } else {
            for part in &m.parts {
                inputs.push(match part {
                    Part::Text(t) => Input::Text(t),
                    Part::Image => Input::Image(images.next().ok_or_else(|| bad("missing image"))?),
                });
            }
        }
    }
    Ok(inputs)
}

pub(super) fn run(api: &Api, req: &ChatRequest, kind: ImageKind, emit: Emit, on: Option<OnStage<'_, '_>>) -> ApiResult<Vec<Choice>> {
    let limit = context(kind);
    let mut system = Vec::new();
    let mut turns = Vec::new();
    for m in &req.messages {
        if m.role == Role::System {
            system.push(m.text.as_str());
        } else if kind == ImageKind::Bagel {
            continue;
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
    if !(1..limit).contains(&opts.max_tokens) {
        return Err(too_long(limit));
    }
    let Loaded::Image(model) = lease.model() else { unreachable!() };
    let interleaved = if kind == ImageKind::Bagel {
        bagel_inputs(req, opts.system_prompt.as_deref(), &pictures)?
    } else {
        Vec::new()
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
        let mut on_text = |piece: &str| {
            activity::token();
            let delta = filter.push(piece);
            text.push_str(&delta);
            gone = activity::cancelled() || (!delta.is_empty() && !emit(i, &delta, false, &[]));
            if gone || filter.hit { Flow::Stop } else { Flow::Continue }
        };
        let (prompt, reply) = match model.as_ref() {
            ImageModel::Janus(j) => j.chat_history(&turns, &pictures, &opts, limit, &mut on_text),
            ImageModel::Bagel(b) => {
                let text_options = TextOptions {
                    // BAGEL drops the prediction of the final pass.
                    max_tokens: opts.max_tokens + 1,
                    temperature: opts.temperature,
                    top_k: opts.top_k,
                    top_p: opts.top_p,
                    seed: opts.seed,
                    think: req.think == Some(true),
                    ..Default::default()
                };
                b.chat_history(&interleaved, &text_options, limit, &mut on_text)
            }
            _ => return Err(ApiError::bad("model does not support vision chat").param("model")),
        }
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

    #[test]
    fn bagel_alias_answers_with_its_own_vision_tower() {
        let dir = TestDir::new("bagel-chat");
        crate::bagel::tiny::write_pipeline(&dir).unwrap();
        let opts = format!(
            "keys_dir=none; update_check=0; log=0; learn_dir=none; model=alias={},device=cpu",
            dir.path().display()
        );
        let api = Api::new(ServerOptions::from_pairs(&opts).unwrap()).unwrap();
        let discover = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{
             "name":"oxinfer_models","arguments":{"model":"alias","action":"oxinfer_chat"}
        }});
        let out = api.handle(&ApiRequest::post_json("/v1/mcp", &discover.to_string())).collect();
        let page: Value = serde_json::from_slice(&out.body).unwrap();
        let row = &page["result"]["structuredContent"]["models"][0];
        assert_eq!(row["id"], "alias", "{page}");
        for name in ["oxinfer_chat", "oxinfer_generate_image", "oxinfer_edit_image"] {
            assert!(row["actions"].as_array().unwrap().iter().any(|a| a == name));
        }
        let mut body = json!({
            "model":"alias","return_token_ids":true,"max_tokens":1,"temperature":0,
            "messages":[{"role":"user","content":"start"},{"role":"assistant","content":"past"},{"role":"user","content":"next"}]
        });
        let full: Value = serde_json::from_slice(&chat(&api, &body, 200).body).unwrap();
        // One token means one actual choice, despite BAGEL's last discarded prediction.
        assert_eq!(full["usage"]["completion_tokens"], 1);
        assert_eq!(full["choices"][0]["finish_reason"], "length");
        assert_eq!(full["usage"]["prompt_tokens"], 20);
        body["reasoning_effort"] = json!("medium");
        let thinking: Value = serde_json::from_slice(&chat(&api, &body, 200).body).unwrap();
        assert!(thinking["usage"]["prompt_tokens"].as_u64().unwrap() > 20);
        body["max_tokens"] = json!(8192);
        chat(&api, &body, 400);

        #[cfg(feature = "media")]
        {
            let png = crate::png::encode_rgb(16, 16, &[31; 16 * 16 * 3]);
            let url = format!("data:image/png;base64,{}", crate::b64::encode(&png));
            body["reasoning_effort"] = json!("none");
            body["max_tokens"] = json!(4);
            body["messages"] = json!([{"role":"user","content":[
                {"type":"text","text":"A"},
                {"type":"image_url","image_url":{"url":url}},
                {"type":"text","text":"B"}]}]);
            let answer: Value = serde_json::from_slice(&chat(&api, &body, 200).body).unwrap();
            // Two text blocks, one 4x4 grid with delimiters, and the answer's start.
            assert_eq!(answer["usage"]["prompt_tokens"], 25);
            let ids: Vec<u32> = serde_json::from_value(answer["prompt_token_ids"].clone()).unwrap();
            assert_eq!((ids[1], ids[22]), (65, 66));
            body["stream"] = json!(true);
            body["stream_options"] = json!({"include_usage":true});
            let stream = chat(&api, &body, 200);
            let wire = std::str::from_utf8(&stream.body).unwrap();
            assert!(wire.ends_with("data: [DONE]\n\n"));
            let text: String = wire
                .lines()
                .filter_map(|s| s.strip_prefix("data: "))
                .filter_map(|s| serde_json::from_str::<Value>(s).ok())
                .filter_map(|s| s.pointer("/choices/0/delta/content")?.as_str().map(String::from))
                .collect();
            assert_eq!(answer["choices"][0]["message"]["content"], text);
        }
    }
}
