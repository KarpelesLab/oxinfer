//! Responses API. Translate the client's history once, then use
//! the chat path for rendering, generation, scheduling and cancellation.
pub(in crate::server) mod store;
use super::*;
use crate::server::ApiRequest;
use std::collections::HashSet;

fn input_error(message: impl Into<String>) -> ApiError {
    ApiError::bad(message).param("input")
}

fn required<'a>(item: &'a Value, key: &str) -> ApiResult<&'a str> {
    item[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| input_error(format!("expected a nonempty {key}")))
}

/// An assistant turn may arrive as a reasoning item, a message and
/// several calls. They share one generation boundary in a chat template.
pub(in crate::server) fn history(body: &Value) -> ApiResult<Vec<Value>> {
    let mut messages = Vec::new();
    if let Some(s) = string(body, "instructions")? {
        messages.push(json!({"role":"system", "content":s}));
    }
    if let Some(text) = body["input"].as_str() {
        messages.push(json!({"role":"user","content":text}));
        return Ok(messages);
    }
    let items = body["input"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| input_error("expected text or a nonempty list of input items"))?;
    let mut seen = HashSet::new();
    let mut pending = HashSet::new();
    let mut reasoning = String::new();
    for item in items {
        let ty = match item.get("type") {
            None => "message",
            Some(t) => t.as_str().ok_or_else(|| input_error("input item type must be a string"))?,
        };
        if !pending.is_empty() && !matches!(ty, "function_call" | "function_call_output") {
            return Err(input_error("missing function_call_output before the next turn"));
        }
        match ty {
            "reasoning" => {
                let mut any = false;
                if let Some(parts) = item["content"].as_array() {
                    for part in parts {
                        if part["type"] != "reasoning_text" {
                            return Err(input_error("expected reasoning_text"));
                        }
                        reasoning.push_str(part["text"].as_str().ok_or_else(|| input_error("expected reasoning text"))?);
                        any = true;
                    }
                }
                if !any && !item["encrypted_content"].is_null() {
                    return Err(input_error("encrypted reasoning cannot be replayed on a local model"));
                }
            }
            "message" => {
                let role = required(item, "role")?;
                if !matches!(role, "system" | "developer" | "user" | "assistant") {
                    return Err(input_error(format!("unsupported message role {role:?}")));
                }
                let mut content = item["content"].clone();
                if !content.is_string() && !content.is_array() {
                    return Err(input_error("message content must be text or a list of parts"));
                }
                let mut message = json!({"role":role});
                if role == "user" {
                    for field in ["pan_and_scan", "max_soft_tokens"] {
                        if let Some(v) = item.get(field) {
                            message[field] = v.clone();
                        }
                    }
                }
                if role == "assistant" {
                    if let Some(parts) = content.as_array_mut() {
                        for p in parts {
                            if p["type"] == "output_text" {
                                p["type"] = "text".into();
                            } else if p["type"] == "refusal" {
                                *p = json!({"type":"text","text":p["refusal"]});
                            }
                        }
                    }
                    if !reasoning.is_empty() {
                        message["reasoning_content"] = std::mem::take(&mut reasoning).into();
                    }
                } else if !reasoning.is_empty() {
                    return Err(input_error("a reasoning item needs its assistant message or call"));
                }
                // Preserve the conversation key when a client expands the
                // opening string to a single text part on a later turn.
                if let Some([part]) = content.as_array().map(Vec::as_slice)
                    && matches!(part["type"].as_str(), Some("input_text" | "text"))
                    && part["text"].is_string()
                {
                    content = part["text"].clone();
                }
                message["content"] = content;
                messages.push(message);
            }
            "function_call" => {
                let id = required(item, "call_id")?;
                let name = required(item, "name")?;
                if !seen.insert(id) {
                    return Err(input_error("duplicate function call_id"));
                }
                pending.insert(id);
                if !item["arguments"].is_string() && !item["arguments"].is_object() {
                    return Err(input_error("function_call requires JSON arguments"));
                }
                if !reasoning.is_empty() || messages.last().is_none_or(|m| m["role"] != "assistant") {
                    messages.push(json!({"role":"assistant","content":"","reasoning_content":std::mem::take(&mut reasoning)}));
                }
                let message = messages.last_mut().unwrap();
                if message["tool_calls"].is_null() {
                    message["tool_calls"] = json!([]);
                }
                message["tool_calls"].as_array_mut().unwrap().push(json!({
                    "id":id,"type":"function","function":{"name":name,"arguments":item["arguments"]},"namespace":item["namespace"]
                }));
            }
            "function_call_output" => {
                let id = required(item, "call_id")?;
                if !pending.remove(id) {
                    return Err(input_error(
                        "function_call_output must answer a preceding function_call with the same call_id",
                    ));
                }
                if !item["output"].is_string() && !item["output"].is_array() {
                    return Err(input_error("function_call_output requires text or a list of parts"));
                }
                messages.push(json!({"role":"tool","tool_call_id":id,"content":item["output"]}));
            }
            t => return Err(input_error(format!("unsupported input item {t:?}"))),
        }
    }
    if !reasoning.is_empty() {
        return Err(input_error("missing assistant message or call after reasoning"));
    }
    if !pending.is_empty() {
        return Err(input_error("each function_call needs a function_call_output"));
    }
    Ok(messages)
}

fn chat_body(body: &Value) -> ApiResult<Value> {
    for k in ["conversation", "prompt"] {
        if !body[k].is_null() {
            return Err(ApiError::bad("send the previous output items in input or use previous_response_id").param(k));
        }
    }
    if count(body, "n")?.is_some_and(|n| n != 1) {
        return Err(ApiError::bad("a response has one output sequence").param("n"));
    }
    if !body["text"].is_null() && !body["text"].is_object() {
        return Err(ApiError::bad("text must be a configuration object").param("text"));
    }
    if !body["reasoning"].is_null() && !body["reasoning"].is_object() {
        return Err(ApiError::bad("reasoning must be a configuration object").param("reasoning"));
    }
    if !body["include"].is_null() && !body["include"].as_array().is_some_and(|a| a.iter().all(Value::is_string)) {
        return Err(ApiError::bad("include must be an array of strings").param("include"));
    }
    if !body["metadata"].is_null() && !body["metadata"].as_object().is_some_and(|m| m.values().all(Value::is_string)) {
        return Err(ApiError::bad("metadata must map strings to strings").param("metadata"));
    }
    if !body["truncation"].is_null() && body["truncation"] != "disabled" {
        return Err(ApiError::bad("automatic input truncation is unavailable").param("truncation"));
    }
    let mut oa = json!({"messages":history(body)?});
    for k in [
        "model",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stream",
        "stop",
        "tools",
        "tool_choice",
        "enable_thinking",
        "top_logprobs",
        "repetition_penalty",
        "no_repeat_ngram_size",
        "reasoning_effort",
        "chat_template_kwargs",
        "pan_and_scan",
        "max_soft_tokens",
    ] {
        if let Some(v) = body.get(k) {
            oa[k] = v.clone();
        }
    }
    if let Some(n) = count(body, "max_output_tokens")? {
        if n == 0 {
            return Err(ApiError::bad("max_output_tokens must be positive").param("max_output_tokens"));
        }
        oa["max_tokens"] = n.into();
    }
    if let Some(effort) = body.pointer("/reasoning/effort") {
        oa["reasoning_effort"] = effort.clone();
    }
    if let Some(format) = body.pointer("/text/format") {
        oa["response_format"] = format.clone();
    }
    if let Some(tool) = body.get("tool_choice").filter(|c| c.is_object()) {
        if tool["type"] != "function" || !tool["name"].is_string() {
            return Err(ApiError::bad("expected a named function").param("tool_choice"));
        }
        oa["tool_choice"] = json!({"type":"function","function":{"name":tool["name"]},"namespace":tool["namespace"]});
    }
    if !body["top_logprobs"].is_null()
        || body["include"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == "message.output_text.logprobs"))
    {
        oa["logprobs"] = true.into();
    }
    Ok(oa)
}

/// The streaming and unstreamed responses share one envelope.
fn envelope(body: &Value, req: &ChatRequest, id: &str) -> ApiResult<Value> {
    let tools = body.get("tools").filter(|v| !v.is_null()).cloned().unwrap_or_else(|| json!([]));
    Ok(json!({
        "id":id,"created_at":now(),"model":req.name,"object":"response","status":"in_progress",
        "output":[],"error":null,"incomplete_details":null,"usage":null,
        "instructions":body["instructions"],"max_output_tokens":req.params.max_tokens,
        "parallel_tool_calls":boolean(body,"parallel_tool_calls")?.unwrap_or(true),
        "tool_choice":body.get("tool_choice").filter(|v|!v.is_null()).cloned().unwrap_or_else(||json!("auto")),
        "tools":tools, "temperature":req.params.temperature, "top_p":req.params.top_p,
        "store":body["store"] == true,"background":body["background"] == true,"previous_response_id":body["previous_response_id"],
        "metadata":body["metadata"],"reasoning":body["reasoning"],
        "text":body.get("text").filter(|v|!v.is_null()).cloned().unwrap_or_else(||json!({"format":{"type":"text"}})),
        "top_logprobs":req.params.logprobs.unwrap_or(0)
    }))
}

fn finish(response: &mut Value, choice: &Choice) -> &'static str {
    let status = if choice.finish == "length" {
        response["incomplete_details"] = json!({"reason":"max_output_tokens"});
        "incomplete"
    } else {
        response["completed_at"] = now().into();
        "completed"
    };
    response["status"] = status.into();
    response["usage"] = json!({
        "input_tokens":choice.prompt_tokens,
        "input_tokens_details":{"cached_tokens":choice.cached_tokens,"cache_write_tokens":0},
        "output_tokens":choice.completion_tokens,
        "output_tokens_details":{"reasoning_tokens":choice.reasoning_tokens},
        "total_tokens":choice.prompt_tokens+choice.completion_tokens,
    });
    if let Some(why) = &choice.host {
        response["usage"]["host_fallback"] = why.clone().into();
    }
    status
}

fn logs(entries: &[LogEntry]) -> Value {
    LogEntry::chat(entries)["content"].take()
}

fn text_part(text: &str, entries: &[LogEntry]) -> Value {
    json!({"type":"output_text","text":text,"annotations":[],"logprobs":logs(entries)})
}

fn message(id: &str, status: &str, content: Vec<Value>) -> Value {
    json!({"id":id,"type":"message","role":"assistant","status":status,"content":content})
}

fn thought(id: &str, status: &str, text: &str) -> Value {
    json!({"id":id,"type":"reasoning","summary":[],"status":status,"content":[{"type":"reasoning_text","text":text}]})
}

fn calls(api: &Api, req: &ChatRequest, response: &Value, choice: &Choice) -> Vec<Value> {
    let mut calls = tool_calls_json(api, &choice.tool_calls, false, &req.namespaced);
    let limit = if response["parallel_tool_calls"] == false { 1 } else { usize::MAX };
    calls
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .take(limit)
        .map(|call| {
            let mut item = json!({"id":api.new_id("fc_"),"type":"function_call","status":"completed",
            "name":call["function"]["name"],"call_id":call["id"],"arguments":call["function"]["arguments"].take()});
            if let Some(ns) = call.get("namespace") {
                item["namespace"] = ns.clone();
            }
            item
        })
        .collect()
}

/// The same template and conversation date as generation, with no
/// speculative estimate for formats that cannot render the prompt here.
pub(in crate::server) fn input_tokens(api: &Api, client: &ApiRequest, mut body: Value) -> ApiResult<Output> {
    if boolean(&body, "background")?.unwrap_or(false) {
        return Err(ApiError::bad("token counting runs synchronously").param("background"));
    }
    store::prepare(api, client, &mut body, true)?;
    let oa = chat_body(&body)?;
    ChatRequest::parse(&oa)?.resolved(api, None)?.check_images(api)?;
    let count = exact_count(api, &oa)?.ok_or_else(|| input_error("an exact token count is unavailable for this model or media"))?;
    Ok(Output::Full(ApiResponse::json(
        200,
        &json!({"object":"response.input_tokens","input_tokens":count}),
    )))
}

pub(in crate::server) fn create(api: &Arc<Api>, client: &ApiRequest, mut body: Value) -> ApiResult<Output> {
    let background = boolean(&body, "background")?.unwrap_or(false);
    let callback = api.callbacks.take(&mut body)?;
    if callback.is_some() && !background {
        return Err(ApiError::bad("callback_url requires background=true").param("callback_url"));
    }
    if background {
        if boolean(&body, "store")? == Some(false) {
            return Err(ApiError::bad("background responses require storage").param("store"));
        }
        if boolean(&body, "stream")?.unwrap_or(false) {
            return Err(ApiError::bad("poll background responses by ID instead of streaming").param("stream"));
        }
        body["store"] = true.into();
    }
    let pending = store::prepare(api, client, &mut body, false)?;
    let oa = chat_body(&body)?;
    let req = ChatRequest::parse(&oa)?.resolved(api, client.session.as_deref())?;
    api.models.check_chat(&req.model)?;
    req.check_images(api)?;
    let id = store::response_id(api, &pending);
    let mut response = envelope(&body, &req, &id)?;
    if background {
        return store::start(
            api,
            client,
            pending.expect("background requested storage"),
            id,
            req,
            response,
            callback,
        );
    }
    if req.params.stream {
        let api = api.clone();
        return Ok(Output::Stream {
            content_type: "text/event-stream".into(),
            producer: Box::new(move |sink| {
                stream(&api, &req, &id, response, pending, sink);
                api.flush_prompt_cache_later(&req.model);
            }),
        });
    }
    generate_response(api, &req, &id, &mut response)?;
    store::save(api, pending, &id, &response)?;
    Ok(Output::Full(ApiResponse::json(200, &response)))
}

fn generate_response(api: &Arc<Api>, req: &ChatRequest, id: &str, response: &mut Value) -> ApiResult<()> {
    let mut choices = run_chat(api, req, id, &mut |_, _, _, _| true, None)?;
    api.flush_prompt_cache_later(&req.model);
    let choice = choices.pop().ok_or_else(crate::server::activity::cancelled_error)?;
    let status = finish(response, &choice);
    let mut output = Vec::new();
    if !choice.thinking.is_empty() {
        output.push(thought(&api.new_id("rs_"), status, &choice.thinking));
    }
    if text_block(&choice.text, &choice.thinking, choice.tool_calls.len()) {
        output.push(message(
            &api.new_id("msg_"),
            status,
            vec![text_part(&choice.text, choice.logprobs.as_deref().unwrap_or_default())],
        ));
    }
    output.extend(calls(api, req, response, &choice));
    response["output"] = Value::Array(output);
    Ok(())
}

/// Number every event, including failures. After the first failed write,
/// stop both generation and any attempt to send trailing events.
struct Events<'a> {
    sink: Sink<'a>,
    sequence: usize,
    connected: bool,
}

impl Events<'_> {
    fn send(&mut self, name: &str, mut value: Value) -> bool {
        if self.connected {
            value["type"] = name.into();
            value["sequence_number"] = self.sequence.into();
            self.sequence += 1;
            self.connected = event(self.sink, name, &value);
        }
        self.connected
    }
}

struct Part {
    id: String,
    thinking: bool,
    text: String,
    logprobs: Vec<LogEntry>,
}

#[derive(Default)]
struct Items {
    done: Vec<Value>,
    part: Option<Part>,
}

impl Items {
    fn delta(&mut self, events: &mut Events<'_>, api: &Api, text: &str, thinking: bool, entries: &[LogEntry]) -> bool {
        if self.part.as_ref().is_some_and(|p| p.thinking != thinking) && !self.close(events, "completed") {
            return false;
        }
        let index = self.done.len();
        if self.part.is_none() {
            let id = api.new_id(if thinking { "rs_" } else { "msg_" });
            let mut item = if thinking {
                thought(&id, "in_progress", "")
            } else {
                message(&id, "in_progress", vec![text_part("", &[])])
            };
            let part = item["content"].as_array_mut().unwrap().pop().unwrap();
            if !events.send("response.output_item.added", json!({"output_index":index,"item":item}))
                || !events.send(
                    "response.content_part.added",
                    json!({"output_index":index,"item_id":id,"content_index":0,"part":part}),
                )
            {
                return false;
            }
            self.part = Some(Part {
                id,
                thinking,
                text: String::new(),
                logprobs: Vec::new(),
            });
        }
        let part = self.part.as_mut().unwrap();
        part.text.push_str(text);
        part.logprobs.extend_from_slice(entries);
        let mut data = json!({"item_id":part.id, "output_index":index, "content_index":0, "delta":text});
        if thinking {
            events.send("response.reasoning_text.delta", data)
        } else {
            data["logprobs"] = logs(entries);
            events.send("response.output_text.delta", data)
        }
    }

    fn close(&mut self, events: &mut Events<'_>, status: &str) -> bool {
        let Some(part) = self.part.take() else { return events.connected };
        let Part {
            id,
            thinking,
            text,
            logprobs,
        } = part;
        let index = self.done.len();
        let mut data = json!({"item_id":id,"output_index":index,"content_index":0,"text":text});
        let item = if thinking {
            if !events.send("response.reasoning_text.done", data) {
                return false;
            }
            thought(&id, status, &text)
        } else {
            let content = text_part(&text, &logprobs);
            data["logprobs"] = content["logprobs"].clone();
            if !events.send("response.output_text.done", data) {
                return false;
            }
            message(&id, status, vec![content])
        };
        if !events.send(
            "response.content_part.done",
            json!({"output_index":index,"item_id":id,"content_index":0,"part":item["content"][0]}),
        ) {
            return false;
        }
        self.complete(events, item)
    }

    fn complete(&mut self, events: &mut Events<'_>, item: Value) -> bool {
        let sent = events.send("response.output_item.done", json!({"output_index":self.done.len(),"item":item}));
        self.done.push(item);
        sent
    }

    // The engine reports parsed calls only when the model closes them.
    // Publish the complete arguments as one delta, including for a call
    // that follows another call with the same name.
    fn call(&mut self, events: &mut Events<'_>, call: Value) -> bool {
        let index = self.done.len();
        let mut added = call.clone();
        added["status"] = "in_progress".into();
        added["arguments"] = "".into();
        events.send("response.output_item.added", json!({"output_index":index,"item":added}))
            && events.send(
                "response.function_call_arguments.delta",
                json!({"output_index":index,"item_id":call["id"],"delta":call["arguments"]}),
            )
            && events.send(
                "response.function_call_arguments.done",
                json!({"output_index":index,"item_id":call["id"],"arguments":call["arguments"],"name":call["name"]}),
            )
            && self.complete(events, call)
    }
}

fn stream(api: &Api, req: &ChatRequest, id: &str, mut response: Value, pending: Option<store::Pending>, sink: Sink) {
    let mut events = Events {
        sink,
        sequence: 0,
        connected: true,
    };
    if !events.send("response.created", json!({"response":response})) || !events.send("response.in_progress", json!({"response":response}))
    {
        return;
    }
    let mut items = Items::default();
    let result = {
        // Keep comments flowing during a cold load or a long prompt.
        let mut stages = Stages::new(&req.name, false);
        let out = std::cell::RefCell::new(&mut events);
        run_chat(
            api,
            req,
            id,
            &mut |_, text, thinking, logs| items.delta(&mut out.borrow_mut(), api, text, thinking, logs),
            Some(&mut |stage| {
                stages.render(stage).is_none_or(|s| {
                    let mut events = out.borrow_mut();
                    events.connected = events.connected && (events.sink)(s.as_bytes());
                    events.connected
                })
            }),
        )
    };
    if !events.connected {
        return;
    }
    let choice = match result.and_then(|mut c| c.pop().ok_or_else(crate::server::activity::cancelled_error)) {
        Ok(c) => c,
        Err(e) => {
            response["error"] = json!({"code":"server_error","message":e.message});
            response["status"] = "failed".into();
            response["output"] = Value::Array(items.done);
            events.send("response.failed", json!({"response":response}));
            return;
        }
    };
    let status = finish(&mut response, &choice);
    if items.part.is_none() && choice.tool_calls.is_empty() && !items.delta(&mut events, api, "", false, &[]) {
        return;
    }
    if !items.close(&mut events, status) {
        return;
    }
    for call in calls(api, req, &response, &choice) {
        if !items.call(&mut events, call) {
            return;
        }
    }
    response["output"] = Value::Array(items.done);
    if let Err(e) = store::save(api, pending, id, &response) {
        response["status"] = "failed".into();
        response["error"] = json!({"code":"server_error","message":e.message});
        events.send("response.failed", json!({"response":response}));
        return;
    }
    events.send(&format!("response.{status}"), json!({"response":response}));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detail_settings_follow_images_in_stored_responses() {
        let mut body = json!({"model":"m","pan_and_scan":true,"max_soft_tokens":512,"input":[
            {"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,YQ=="}]},
            {"role":"user","pan_and_scan":false,"max_soft_tokens":80,"content":[{"type":"input_image","image_url":"data:image/png;base64,Yg=="}]},
            {"role":"user","content":"Just text"},
            {"role":"user","pan_and_scan":null,"max_soft_tokens":null,"content":[{"type":"input_file","file_data":"data:image/png;base64,Yw=="}]}
        ]});
        store::keep_image_settings(&mut body).unwrap();
        assert!(body["input"][2].get("pan_and_scan").is_none());
        // A later turn changes the defaults. The previous images still
        // have their own budgets, including the explicit per-turn override.
        body["pan_and_scan"] = false.into();
        body["max_soft_tokens"] = 64.into();
        let req = ChatRequest::parse(&chat_body(&body).unwrap()).unwrap();
        assert_eq!(req.messages.len(), 4);
        for (message, expected) in req.messages.iter().zip([(true, 512), (false, 80), (false, 64), (true, 512)]) {
            assert_eq!((message.pan_and_scan, message.max_soft_tokens), expected);
        }
    }

    #[test]
    fn replay_a_reasoning_turn_with_parallel_calls() {
        let value = chat_body(&json!({
            "model":"m","instructions":"Answer briefly.",
            "input":[
                {"role":"user","content":[{"type":"input_text","text":"check both"}]},
                {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"consider both"}]},
                {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking."}]},
                {"type":"function_call","id":"fc1","call_id":"a","name":"left","arguments":"{}"},
                {"type":"function_call","id":"fc2","call_id":"b","name":"right","arguments":"{\"x\":2}"},
                {"type":"function_call_output","call_id":"b","output":[{"type":"input_text","text":"B"}]},
                {"type":"function_call_output","call_id":"a","output":"A"}
            ],
            "tools":[{"type":"function","name":"left"},{"type":"function","name":"right"}],
            "tool_choice":{"type":"function","name":"left"},
            "reasoning":{"effort":"none"}, "max_output_tokens":42
        }))
        .unwrap();
        let req = ChatRequest::parse(&value).unwrap();
        let messages = &req.messages;
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[0].text, "Answer briefly.");
        assert_eq!(messages[1].text, "check both");
        assert_eq!(messages[2].text, "Checking.");
        assert_eq!(messages[2].reasoning.as_deref(), Some("consider both"));
        assert_eq!(messages[2].tool_calls[1].1.arguments["x"], 2);
        assert_eq!(messages[3].name.as_deref(), Some("right"));
        assert_eq!(messages[4].name.as_deref(), Some("left"));
        assert_eq!(req.think, Some(false));
        assert_eq!(req.params.max_tokens, Some(42));
    }

    #[test]
    fn refuse_missing_or_ambiguous_tool_results() {
        let call = json!({"type":"function_call","call_id":"x","name":"test","arguments":"{}"});
        let answer = json!({"type":"function_call_output","call_id":"x","output":"ok"});
        let turn = json!({"role":"user","content":"next"});
        for input in [
            json!([call]),
            json!([answer]),
            json!([call, call, answer]),
            json!([call, answer, answer]),
            json!([call, turn, answer]),
            json!([call, answer, call, answer]),
            json!([{"type":"reasoning","encrypted_content":"unknown"},turn]),
            json!([{"type":"item_reference","id":"x"}]),
            json!([]),
        ] {
            assert_eq!(history(&json!({"input":input})).unwrap_err().param, Some("input"), "{input}");
        }
    }

    #[test]
    fn function_events_share_indexes_and_stop_at_disconnect() {
        let call =
            json!({"type":"function_call","id":"fc_1","call_id":"call_1","arguments":"{\"x\":3}","name":"read","status":"completed"});
        for stop in 1..=5 {
            let mut out = Vec::new();
            let mut sink = |bytes: &[u8]| {
                let data = std::str::from_utf8(bytes)
                    .unwrap()
                    .lines()
                    .nth(1)
                    .unwrap()
                    .strip_prefix("data: ")
                    .unwrap();
                out.push(serde_json::from_str::<Value>(data).unwrap());
                out.len() < stop
            };
            let mut events = Events {
                sink: &mut sink,
                sequence: 0,
                connected: true,
            };
            let mut items = Items::default();
            assert_eq!(items.call(&mut events, call.clone()), stop > 4);
            assert_eq!(out.len(), stop.min(4));
            for (i, event) in out.iter().enumerate() {
                assert_eq!(event["sequence_number"], i);
                assert_eq!(event["output_index"], 0);
            }
            assert_eq!(out[0]["item"]["arguments"], "");
            if stop > 4 {
                assert_eq!(out[1]["item_id"], call["id"]);
                assert_eq!(out[1]["delta"], call["arguments"]);
                assert_eq!(out[2]["arguments"], call["arguments"]);
                assert_eq!(out[3]["item"], call);
            }
        }
    }
}
