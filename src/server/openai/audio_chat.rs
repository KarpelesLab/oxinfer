//! Text chat with an optional recording on the last turn, through a shared speech checkpoint.
use super::{
    Api, ApiError, ApiResult, ChatRequest, Choice, Emit, Kind, Loaded, MediaPart, OnStage, ResponseFormat, Role, StopFilter, TempFiles,
    choice_seed, random_seed,
};
use crate::server::activity;
use crate::zonos::small::Text;

pub(super) fn check(req: &ChatRequest) -> ApiResult<()> {
    let p = &req.params;
    if req.profile.is_some()
        || !req.tools.is_empty()
        || req.think == Some(true)
        || req.effort.is_some()
        || !matches!(req.response_format, ResponseFormat::Text)
    {
        return Err(ApiError::bad(
            "ZONOS3-Small answers in plain text without tools, thinking, structured output or profiles",
        ));
    }
    if p.max_tokens.is_some_and(|v| !(1..16384).contains(&v)) {
        return Err(ApiError::bad("leave room for the question within 16384 tokens").param("max_tokens"));
    }
    if req.return_token_ids
        || p.logprobs.is_some()
        || p.min_p.is_some_and(|v| v > 0.0)
        || p.repetition_penalty.is_some_and(|v| v != 1.0)
        || p.no_repeat_ngram.is_some_and(|v| v != 0)
    {
        return Err(ApiError::bad(
            "ZONOS3-Small supports temperature, top_k, top_p and seed without penalties, token IDs or log probabilities",
        ));
    }
    let mut turns = req.messages.as_slice();
    if let [system, rest @ ..] = turns
        && system.role == Role::System
        && system.media.is_empty()
    {
        turns = rest;
    }
    let Some((user, history)) = turns.split_last() else {
        return Err(ApiError::bad("audio chat needs a user message").param("messages"));
    };
    if req.messages.iter().any(|m| m.task.is_some() || !m.tool_calls.is_empty())
        || user.role != Role::User
        || !matches!(user.media.as_slice(), [] | [MediaPart::Audio(..)])
        || user.text.trim().is_empty() && user.media.is_empty()
        || !history.len().is_multiple_of(2)
        || history.iter().enumerate().any(|(i, m)| {
            m.text.trim().is_empty() || !m.media.is_empty() || m.role != if i % 2 == 0 { Role::User } else { Role::Assistant }
        })
    {
        return Err(ApiError::bad(
            "expected optional system text, alternating user and assistant text turns, then user text, one recording, or both",
        )
        .param("messages"));
    }
    if req.caption && (req.messages[0].role == Role::System || user.media.is_empty()) {
        return Err(ApiError::bad("caption mode takes one recording without a system message").param("caption"));
    }
    Ok(())
}

pub(super) fn run(api: &Api, req: &ChatRequest, emit: Emit, on: Option<OnStage<'_, '_>>) -> ApiResult<Vec<Choice>> {
    check(req)?;
    let mut temp = TempFiles::default();
    let messages = req.messages(api, &mut temp)?;
    let user = messages.last().expect("validated");
    let (pcm, rate) = if let Some(path) = user.media.audios.first() {
        let (pcm, rate) =
            crate::voice_isolator::load_audio(path).map_err(|e| ApiError::bad(format!("decode audio: {e:#}")).param("messages"))?;
        if rate == 0 || pcm.is_empty() || pcm.len() as f64 / rate as f64 > 300.0 {
            return Err(ApiError::bad("ZONOS3-Small takes a recording of up to 300 seconds").param("messages"));
        }
        (pcm, rate)
    } else {
        (Vec::new(), 44100)
    };
    let mut lease = api.models.acquire_with(&req.model, Kind::Speech, on)?;
    let spec = lease.spec();
    let p = &req.params;
    let seed = p.seed.unwrap_or_else(random_seed);
    let start = usize::from(messages[0].role == Role::System);
    let mut o = Text {
        caption: req.caption,
        history: messages[start..messages.len() - 1]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[user, assistant]| (user.content.clone(), assistant.content.clone()))
            .collect(),
        instructions: if req.caption {
            None
        } else if start == 1 {
            Some(messages[0].content.clone())
        } else {
            spec.option("system").map(str::to_owned)
        },
        ..Default::default()
    };
    o.max_tokens = p
        .max_tokens
        .or_else(|| spec.option("max_tokens")?.parse().ok())
        .unwrap_or(o.max_tokens);
    o.temperature = p
        .temperature
        .or_else(|| spec.option("temperature")?.parse().ok())
        .unwrap_or(o.temperature);
    o.top_p = p.top_p.or_else(|| spec.option("top_p")?.parse().ok()).unwrap_or(o.top_p);
    o.top_k = p.top_k.or_else(|| spec.option("top_k")?.parse().ok()).unwrap_or(o.top_k);
    let Loaded::ZonosSmall(z) = lease.model() else {
        return Err(ApiError::bad("expected a ZONOS3-Small speech model").param("model"));
    };
    let mut choices = Vec::with_capacity(p.n);
    for i in 0..p.n {
        if activity::cancelled() {
            return Err(activity::cancelled_error());
        }
        o.seed = choice_seed(seed, i);
        let (reply, prompt_tokens, completion_tokens) = z.chat_counted(&pcm, rate, &user.content, &o).map_err(|e| {
            if activity::cancelled() {
                activity::cancelled_error()
            } else {
                ApiError::bad(format!("{e:#}")).param("messages")
            }
        })?;
        let mut filter = StopFilter::new(&p.stop);
        let mut text = filter.push(&reply);
        text.push_str(&filter.finish());
        if !text.is_empty() && !emit(i, &text, false, &[]) {
            break;
        }
        choices.push(Choice {
            logprobs: None,
            finish: if !filter.hit && completion_tokens == o.max_tokens {
                "length"
            } else {
                "stop"
            },
            stop_sequence: filter.which,
            prompt_tokens,
            completion_tokens,
            generated_chars: text.chars().count(),
            token_ids: None,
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
    use serde_json::json;
    #[test]
    fn zonos_small_chat_accepts_text_history_and_one_final_recording() {
        let question = json!({"role":"user","content":[{"type":"text","text":"What do you hear?"},{"type":"input_audio","input_audio":{"format":"wav","data":"AA=="}}]});
        let system = json!({"role":"system","content":"Answer briefly."});
        let valid = |messages: serde_json::Value| {
            ChatRequest::parse(&json!({"model":"z","messages":messages}))
                .and_then(|r| check(&r))
                .is_ok()
        };
        assert!(valid(json!([system, question])));
        let user = json!({"role":"user","content":"Hello"});
        let reply = json!({"role":"assistant","content":"Hi"});
        assert!(valid(json!([system, user, reply, question])));
        assert!(!valid(json!([question, reply, user])));
        let recording = json!({"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav","data":"AA=="}}]});
        let caption = |messages: serde_json::Value| {
            ChatRequest::parse(&json!({"model":"z","caption":true,"messages":messages}))
                .and_then(|r| check(&r))
                .is_ok()
        };
        assert!(caption(json!([recording])));
        assert!(caption(json!([user, reply, recording])));
        assert!(!caption(json!([user])));
        assert!(!caption(json!([system, recording])));
        assert!(valid(json!([{"role":"user","content":"Hello"}])));
        assert!(!valid(json!([question, question])));
        assert!(!valid(json!([system])));
        assert!(!valid(
            json!([{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}])
        ));
    }
}
