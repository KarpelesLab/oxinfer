//! Amazon Ergo's chat format (the `chat_template.jinja` of Amazon-FMR/Ergo): turns are
//! `Label<ctrl0>...<ctrl100>` joined by a newline, the labels `System`, `User`, `Assistant` and
//! `CodeExecutor` (a tool's result). There is no `<bos>`. Without a system message the template
//! writes its own. An assistant turn always opens a reasoning block, `<ctrl1>...<ctrl2>`, empty
//! when the reply has none (and closed by the generation prompt when thinking is off); tool
//! calls are `<ctrl3>{"name":...,"arguments":{...}}<ctrl4>` after the text. The tools are
//! declared at the end of the system turn, as one line of JSON in a fenced block.

use crate::chat::ChatFormat;
use crate::tools::{ToolCall, ToolResult, ToolSpec};
use serde_json::{Map, Value};

/// The system turn of a conversation that has none.
pub const DEFAULT_SYSTEM: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.";

pub struct ErgoChat;

impl ErgoChat {
    fn assistant(think: bool) -> &'static str {
        if think {
            "\nAssistant<ctrl0><ctrl1>"
        } else {
            "\nAssistant<ctrl0><ctrl1><ctrl2>"
        }
    }

    /// A tool's schema as the template writes it: the client's keys in their order, with
    /// `"type": "object"` and an empty `properties` where the root has none.
    fn schema(parameters: &Value) -> Value {
        let empty = Map::new();
        let p = parameters.as_object().unwrap_or(&empty);
        let mut out = Map::new();
        if !p.contains_key("type") {
            out.insert("type".into(), "object".into());
            if !p.contains_key("properties") {
                out.insert("properties".into(), Value::Object(Map::new()));
            }
        }
        for (k, v) in p {
            out.insert(k.clone(), v.clone());
            if k == "type" && !p.contains_key("properties") {
                out.insert("properties".into(), Value::Object(Map::new()));
            }
        }
        Value::Object(out)
    }

    fn tools_block(tools: &[ToolSpec]) -> String {
        let defs: Vec<Value> = tools
            .iter()
            .map(|t| {
                serde_json::json!({"type": "function", "function": {
                    "name": t.name, "description": t.description, "parameters": Self::schema(&t.parameters)}})
            })
            .collect();
        format!("\nThe tool definition is:\n\n```json\n{}\n```", Value::Array(defs))
    }

    fn call(c: &ToolCall) -> String {
        let v = serde_json::json!({"name": c.name, "arguments": Value::Object(c.arguments.clone())});
        format!("<ctrl3>{v}<ctrl4>")
    }
}

impl ChatFormat for ErgoChat {
    fn conversation_start(&self, system: Option<&str>, think: bool) -> String {
        self.conversation_start_tools(system, think, &[])
    }
    fn user_turn(&self, content: &str, think: bool) -> String {
        format!("\nUser<ctrl0>{content}<ctrl100>{}", Self::assistant(think))
    }
    fn end_of_model_turn(&self) -> String {
        "<ctrl100>".to_string()
    }
    fn end_of_turn_token(&self) -> &'static str {
        "<ctrl100>"
    }
    fn think_tokens(&self) -> (&'static str, &'static str) {
        ("<ctrl1>", "<ctrl2>")
    }
    fn starts_in_thinking(&self, think: bool) -> bool {
        think
    }
    fn conversation_start_tools(&self, system: Option<&str>, _think: bool, tools: &[ToolSpec]) -> String {
        let mut s = format!("System<ctrl0>{}", system.unwrap_or(DEFAULT_SYSTEM));
        if !tools.is_empty() {
            s.push_str(&Self::tools_block(tools));
        }
        s + "<ctrl100>"
    }
    fn tool_call_marker(&self) -> &'static str {
        "<ctrl3>"
    }
    fn parse_tool_calls(&self, raw: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for part in raw.split("<ctrl3>").skip(1) {
            let body = part.split("<ctrl4>").next().unwrap_or(part).trim();
            // (The object runs to the end of its JSON value, whatever follows.)
            let mut de = serde_json::Deserializer::from_str(body).into_iter::<Value>();
            let Some(Ok(Value::Object(o))) = de.next() else { continue };
            let Some(name) = o.get("name").and_then(Value::as_str) else {
                continue;
            };
            let arguments = match o.get("arguments") {
                Some(Value::Object(a)) => a.clone(),
                Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_default(),
                _ => Map::new(),
            };
            calls.push(ToolCall {
                name: name.to_string(),
                arguments,
            });
        }
        calls
    }
    fn tool_results(&self, results: &[ToolResult], think: bool) -> String {
        // The assistant turn ended (<ctrl100> was sampled, not fed); each result is a turn.
        let mut s = String::from("<ctrl100>");
        for r in results {
            s.push_str("\nCodeExecutor<ctrl0>");
            s.push_str(&r.content);
            s.push_str("<ctrl100>");
        }
        s + Self::assistant(think)
    }
    fn assistant_text(&self, content: &str, calls: &[ToolCall]) -> String {
        self.assistant_text_after(content, calls, false)
    }
    /// A past reply keeps no reasoning: after a generation prompt that left the block open, it
    /// closes it first.
    fn assistant_text_after(&self, content: &str, calls: &[ToolCall], think: bool) -> String {
        let mut s = String::from(if think { "<ctrl2>" } else { "" });
        s.push_str(content);
        for c in calls {
            s.push_str(&Self::call(c));
        }
        s
    }
    /// Every reply keeps its reasoning: `<ctrl1>REASONING<ctrl2>`, then the text and calls.
    fn assistant_text_reasoned(&self, reasoning: &str, content: &str, calls: &[ToolCall], _current: bool, _think: bool) -> Option<String> {
        Some(reasoning.to_string() + &self.assistant_text_after(content, calls, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<ToolSpec> {
        serde_json::from_value(serde_json::json!([
            {"name": "get_weather", "description": "Weather in a city (°C)",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
            {"name": "now", "description": "", "parameters": {"type": "object", "properties": {}}},
        ]))
        .unwrap()
    }

    const TOOLS: &str = "\nThe tool definition is:\n\n```json\n[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather in a city (°C)\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}},{\"type\":\"function\",\"function\":{\"name\":\"now\",\"description\":\"\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]\n```";

    /// The renderings of the release's own template (transformers' `apply_chat_template` on
    /// Amazon-FMR/Ergo's `chat_template.jinja`, 2026-12-02).
    #[test]
    fn matches_template() {
        let f = ErgoChat;
        assert_eq!(
            f.first_turn(None, true, &[], "Hello  there"),
            format!("System<ctrl0>{DEFAULT_SYSTEM}<ctrl100>\nUser<ctrl0>Hello  there<ctrl100>\nAssistant<ctrl0><ctrl1>")
        );
        assert_eq!(
            f.first_turn(Some("Be brief."), false, &[], "Hi"),
            "System<ctrl0>Be brief.<ctrl100>\nUser<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>"
        );
        assert_eq!(
            f.first_turn(Some("Be brief."), false, &tools(), "Weather in Kyoto?"),
            format!("System<ctrl0>Be brief.{TOOLS}<ctrl100>\nUser<ctrl0>Weather in Kyoto?<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>")
        );
        // A conversation with a tool call, its result and a second reply, turn by turn as the
        // engine feeds it: the template's text for the whole history.
        let call = ToolCall {
            name: "get_weather".into(),
            arguments: serde_json::from_str(r#"{"city": "Kyoto"}"#).unwrap(),
        };
        let mut s = f.first_turn(None, true, &tools(), "Weather in Kyoto?");
        s += &f.assistant_text_after("Let me check.", std::slice::from_ref(&call), true);
        let result = ToolResult {
            name: "get_weather".into(),
            content: "{\"temp\": 21}".into(),
        };
        s += &f.tool_results(&[result], false);
        s += &f.assistant_text_after("21 °C.", &[], false);
        s += &f.end_of_model_turn();
        s += &f.user_turn("Thanks", true);
        let want = format!(
            "System<ctrl0>{DEFAULT_SYSTEM}{TOOLS}<ctrl100>\nUser<ctrl0>Weather in Kyoto?<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>Let me check.<ctrl3>{{\"name\":\"get_weather\",\"arguments\":{{\"city\":\"Kyoto\"}}}}<ctrl4><ctrl100>\nCodeExecutor<ctrl0>{{\"temp\": 21}}<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>21 °C.<ctrl100>\nUser<ctrl0>Thanks<ctrl100>\nAssistant<ctrl0><ctrl1>"
        );
        assert_eq!(s, want);
    }

    #[test]
    fn schemas_and_calls() {
        // The template's defaults for a schema without a root type or properties.
        let s = |v: Value| ErgoChat::schema(&v).to_string();
        assert_eq!(s(serde_json::json!({})), r#"{"type":"object","properties":{}}"#);
        assert_eq!(s(serde_json::json!({"type": "object"})), r#"{"type":"object","properties":{}}"#);
        assert_eq!(
            s(serde_json::json!({"properties": {"a": {}}, "required": ["a"]})),
            r#"{"type":"object","properties":{"a":{}},"required":["a"]}"#
        );
        let f = ErgoChat;
        let calls = f.parse_tool_calls(
            "Sure.<ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Kyoto\"}}<ctrl4><ctrl3>{\"name\": \"now\", \"arguments\": {}}<ctrl4>",
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(
            (calls[0].name.as_str(), calls[0].arguments["city"].as_str()),
            ("get_weather", Some("Kyoto"))
        );
        assert_eq!((calls[1].name.as_str(), calls[1].arguments.len()), ("now", 0));
        assert!(f.parse_tool_calls("<ctrl3>not json<ctrl4>").is_empty());
        assert_eq!(
            ErgoChat::call(&calls[0]),
            "<ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Kyoto\"}}<ctrl4>"
        );
    }
}
