//! Tool (function) calling: tool declarations in each model family's own syntax, parsing of the
//! calls a model emits, and a few built-in tools for the command line. The host runs the tools;
//! `chat::ChatFormat` feeds the results back in the format the model was trained on.
//!
//! Gemma 4 declares tools as `<|tool>declaration:NAME{...}<tool|>` in the system turn and calls
//! them with `<|tool_call>call:NAME{key:<|"|>value<|"|>}<tool_call|>`; Qwen 3.5 / 3.8 lists JSON
//! schemas inside `<tools>` and calls with `<tool_call><function=NAME><parameter=key>value
//! </parameter></function></tool_call>`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// A tool the model may call: a name, what it does, and a JSON schema (`type: object`) for its
/// arguments.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default = "empty_object")]
    pub parameters: Value,
}

impl ToolSpec {
    /// A tool by its name, description and JSON Schema of its arguments.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

fn empty_object() -> Value {
    json!({ "type": "object", "properties": {} })
}

/// The XML formats write string arguments without quotes and other
/// arguments as JSON. Only Glimmer decodes quoted JSON strings too.
fn bare_argument(tools: &[ToolSpec], name: &str, key: &str, value: &str, glimmer: bool) -> Value {
    let text = || Value::String(value.to_string());
    let schema = tools.iter().find(|t| t.name == name).map(|t| &t.parameters);
    if schema.and_then(|s| s.get("properties")?.get(key)?.get("type")?.as_str()) == Some("string") {
        return text();
    }
    let Ok(parsed) = serde_json::from_str::<Value>(if glimmer { value } else { value.trim() }) else {
        return text();
    };
    if (!glimmer && parsed.is_string()) || schema.is_some_and(|s| crate::constrain::schema::bare_is_string(s, key, &parsed)) {
        text()
    } else {
        parsed
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

impl ToolCall {
    pub fn new(name: impl Into<String>, arguments: Map<String, Value>) -> Self {
        Self {
            name: name.into(),
            arguments,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolResult {
    pub name: String,
    pub content: String,
}

impl ToolResult {
    pub fn new(name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            content: content.into(),
        }
    }
}

// ---- Gemma 4 ------------------------------------------------------------------------------------

pub mod gemma {
    use super::*;

    const Q: &str = "<|\"|>";

    /// A value in Gemma's argument syntax (strings in `<|"|>` quotes, keys bare).
    pub fn format_argument(v: &Value) -> String {
        match v {
            Value::Null => "null".into(),
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            Value::String(s) => format!("{Q}{s}{Q}"),
            Value::Array(a) => format!("[{}]", a.iter().map(format_argument).collect::<Vec<_>>().join(",")),
            Value::Object(o) => {
                let mut keys: Vec<&String> = o.keys().collect();
                keys.sort();
                format!(
                    "{{{}}}",
                    keys.iter()
                        .map(|k| format!("{k}:{}", format_argument(&o[*k])))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            }
        }
    }

    fn quoted_list(items: &[Value]) -> String {
        items
            .iter()
            .filter_map(|v| v.as_str())
            .map(|s| format!("{Q}{s}{Q}"))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// The template's `format_parameters`: one entry per property, sorted by name.
    fn format_parameters(props: &Map<String, Value>) -> String {
        let mut keys: Vec<&String> = props.keys().collect();
        keys.sort();
        let mut out = Vec::new();
        for k in keys {
            let p = &props[k];
            let ty = p["type"].as_str().unwrap_or("string").to_uppercase();
            let mut fields = Vec::new();
            if let Some(d) = p["description"].as_str() {
                fields.push(format!("description:{Q}{d}{Q}"));
            }
            if ty == "STRING"
                && let Some(e) = p["enum"].as_array()
            {
                fields.push(format!("enum:{}", format_argument(&Value::Array(e.clone()))));
            }
            if ty == "ARRAY"
                && let Some(items) = p["items"].as_object()
            {
                let mut item_keys: Vec<&String> = items.keys().collect();
                item_keys.sort();
                let mut parts = Vec::new();
                for ik in item_keys {
                    let iv = &items[ik];
                    match ik.as_str() {
                        "properties" => parts.push(format!(
                            "properties:{{{}}}",
                            iv.as_object().map(format_parameters).unwrap_or_default()
                        )),
                        "required" => parts.push(format!("required:[{}]", quoted_list(iv.as_array().map(|a| &a[..]).unwrap_or(&[])))),
                        "type" => parts.push(format!(
                            "type:{}",
                            format_argument(&Value::String(iv.as_str().unwrap_or("string").to_uppercase()))
                        )),
                        _ if !iv.is_null() => parts.push(format!("{ik}:{}", format_argument(iv))),
                        _ => {}
                    }
                }
                fields.push(format!("items:{{{}}}", parts.join(",")));
            }
            if p["nullable"].as_bool() == Some(true) {
                fields.push("nullable:true".into());
            }
            if ty == "OBJECT" {
                if let Some(sub) = p["properties"].as_object() {
                    fields.push(format!("properties:{{{}}}", format_parameters(sub)));
                }
                if let Some(r) = p["required"].as_array().filter(|r| !r.is_empty()) {
                    fields.push(format!("required:[{}]", quoted_list(r)));
                }
            }
            fields.push(format!("type:{Q}{ty}{Q}"));
            out.push(format!("{k}:{{{}}}", fields.join(",")));
        }
        out.join(",")
    }

    /// `<|tool>declaration:...<tool|>` for one tool (the template's `format_function_declaration`).
    pub fn declaration(t: &ToolSpec) -> String {
        let mut s = format!("<|tool>declaration:{}{{description:{Q}{}{Q}", t.name, t.description);
        let p = &t.parameters;
        if p.is_object() && !p.as_object().unwrap().is_empty() {
            s.push_str(",parameters:{");
            if let Some(props) = p["properties"].as_object().filter(|m| !m.is_empty()) {
                s.push_str(&format!("properties:{{{}}},", format_parameters(props)));
            }
            if let Some(r) = p["required"].as_array().filter(|r| !r.is_empty()) {
                s.push_str(&format!("required:[{}],", quoted_list(r)));
            }
            if let Some(ty) = p["type"].as_str() {
                s.push_str(&format!("type:{Q}{}{Q}}}", ty.to_uppercase()));
            }
        }
        s.push_str("}<tool|>");
        s
    }

    /// A tool result block, `<|tool_response>response:NAME{value:...}<tool_response|>`.
    pub fn response(r: &ToolResult) -> String {
        format!(
            "<|tool_response>response:{}{{value:{}}}<tool_response|>",
            r.name,
            format_argument(&Value::String(r.content.clone()))
        )
    }

    /// A call as the model writes it, `<|tool_call>call:NAME{...}<tool_call|>` (for a past reply
    /// rendered again).
    pub fn call(c: &ToolCall) -> String {
        format!(
            "<|tool_call>call:{}{}<tool_call|>",
            c.name,
            format_argument(&Value::Object(c.arguments.clone()))
        )
    }

    /// Parses Gemma's argument syntax: `{key:<|"|>text<|"|>,n:3,flag:true,list:[...],obj:{...}}`.
    struct Parser<'a> {
        s: &'a str,
        i: usize,
    }

    impl Parser<'_> {
        fn rest(&self) -> &str {
            &self.s[self.i..]
        }
        fn skip_ws(&mut self) {
            while self.rest().starts_with(char::is_whitespace) {
                self.i += self.rest().chars().next().unwrap().len_utf8();
            }
        }
        fn value(&mut self) -> Option<Value> {
            self.skip_ws();
            let r = self.rest();
            if let Some(after) = r.strip_prefix(Q) {
                let end = after.find(Q)?;
                let v = after[..end].to_string();
                self.i += Q.len() + end + Q.len();
                return Some(Value::String(v));
            }
            if r.starts_with('{') {
                return self.object().map(Value::Object);
            }
            if r.starts_with('[') {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    if self.rest().starts_with(']') {
                        self.i += 1;
                        return Some(Value::Array(items));
                    }
                    let at = self.i;
                    items.push(self.value()?);
                    self.skip_ws();
                    if self.rest().starts_with(',') {
                        self.i += 1;
                    }
                    // An unclosed list (a call cut short) or a stray `}`: nothing was read.
                    if self.i == at {
                        return None;
                    }
                }
            }
            // A bare literal up to the next delimiter.
            let end = r.find([',', '}', ']']).unwrap_or(r.len());
            let lit = r[..end].trim().to_string();
            self.i += end;
            Some(serde_json::from_str(&lit).unwrap_or(Value::String(lit)))
        }
        fn object(&mut self) -> Option<Map<String, Value>> {
            self.skip_ws();
            if !self.rest().starts_with('{') {
                return None;
            }
            self.i += 1;
            let mut m = Map::new();
            loop {
                self.skip_ws();
                if self.rest().starts_with('}') {
                    self.i += 1;
                    return Some(m);
                }
                let colon = self.rest().find(':')?;
                let key = self.rest()[..colon].trim().trim_matches('"').replace(Q, "");
                self.i += colon + 1;
                let v = self.value()?;
                m.insert(key, v);
                self.skip_ws();
                if self.rest().starts_with(',') {
                    self.i += 1;
                }
            }
        }
    }

    /// Every `<|tool_call>call:NAME{...}<tool_call|>` in `raw` (decoded with special tokens).
    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        let mut rest = raw;
        while let Some(start) = rest.find("<|tool_call>") {
            let body = &rest[start + "<|tool_call>".len()..];
            let end = body.find("<tool_call|>").unwrap_or(body.len());
            let call = body[..end].trim();
            let call = call.strip_prefix("call:").unwrap_or(call);
            let brace = call.find('{').unwrap_or(call.len());
            let name = call[..brace].trim().to_string();
            let mut p = Parser { s: call, i: brace };
            let arguments = if brace < call.len() {
                p.object().unwrap_or_default()
            } else {
                Map::new()
            };
            if !name.is_empty() {
                calls.push(ToolCall { name, arguments });
            }
            rest = &body[end..];
        }
        calls
    }
}

// ---- Mistral (Large 4) ---------------------------------------------------------------------------

pub mod mistral {
    use super::*;

    /// `[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]`: the function schemas as the template's `tojson`
    /// writes them.
    pub fn available_tools(tools: &[ToolSpec]) -> String {
        let list: Vec<Value> = tools
            .iter()
            .map(
                |t| json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } }),
            )
            .collect();
        format!("[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]", qwen::py_json(&Value::Array(list)))
    }

    /// Every `[TOOL_CALLS]NAME[ARGS]{...}` (arguments as JSON; a JSON string holding an object is
    /// read too).
    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for part in raw.split("[TOOL_CALLS]").skip(1) {
            let Some((name, args)) = part.split_once("[ARGS]") else { continue };
            let args = args.trim();
            // The arguments run to the end of the JSON value (the reply may go on after it).
            let mut de = serde_json::Deserializer::from_str(args).into_iter::<Value>();
            let arguments = match de.next() {
                Some(Ok(Value::Object(o))) => o,
                Some(Ok(Value::String(s))) => serde_json::from_str(&s).unwrap_or_default(),
                _ => Map::new(),
            };
            calls.push(ToolCall {
                name: name.trim().to_string(),
                arguments,
            });
        }
        calls
    }

    /// A call as the model writes it: `[TOOL_CALLS]NAME[ARGS]{...}`, the arguments as the
    /// template's `tojson` writes them (", " and ": " separators, as mistral-common's
    /// `json.dumps`).
    pub fn call(c: &ToolCall) -> String {
        format!("[TOOL_CALLS]{}[ARGS]{}", c.name, arguments(c))
    }

    /// The arguments of a call as mistral-common writes them from tokenizer v11 on
    /// (`json.dumps(arguments, ensure_ascii=False)`).
    pub fn arguments(c: &ToolCall) -> String {
        qwen::py_json(&Value::Object(c.arguments.clone()))
    }

    /// The function schemas between `[AVAILABLE_TOOLS]` and `[/AVAILABLE_TOOLS]`.
    pub fn tools_json(tools: &[ToolSpec]) -> String {
        let text = available_tools(tools);
        text["[AVAILABLE_TOOLS]".len()..text.len() - "[/AVAILABLE_TOOLS]".len()].to_string()
    }

    /// A tool message: `[TOOL_RESULTS]content[/TOOL_RESULTS]`.
    pub fn response(r: &ToolResult) -> String {
        format!("[TOOL_RESULTS]{}[/TOOL_RESULTS]", r.content)
    }
}

// ---- DeepSeek V4 (DSML) -------------------------------------------------------------------------

pub mod deepseek {
    use super::*;

    pub(crate) const DSML: &str = "｜DSML｜";

    /// The names of the DSML tags: the block of calls, a call, a parameter.
    pub(super) struct Tags {
        pub block: &'static str,
        pub invoke: &'static str,
        pub parameter: &'static str,
    }

    const V4: Tags = Tags {
        block: "tool_calls",
        invoke: "invoke",
        parameter: "parameter",
    };

    /// The "## Tools" section DeepSeek V4's encoder (`render_tools`) adds to the system prompt.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        tools_block_with(&V4, tools)
    }

    pub(super) fn tools_block_with(tags: &Tags, tools: &[ToolSpec]) -> String {
        let (head, tail) = tools_block_frame(tags);
        format!("{head}{}{tail}", tool_schemas(tools))
    }

    /// The schemas of the tools block: one JSON object per line.
    pub(super) fn tool_schemas(tools: &[ToolSpec]) -> String {
        let schemas: Vec<String> = tools
            .iter()
            .map(|t| to_json(&json!({ "name": t.name, "description": t.description, "parameters": t.parameters })))
            .collect();
        schemas.join("\n")
    }

    /// JSON as the encoders' `to_json` writes it (Python's `json.dumps(value,
    /// ensure_ascii=False)`): `", "` and `": "` separators, keys in order, non-ASCII text as it
    /// is, and numbers as Python prints them (`1e-05`, `1e+16` where serde_json writes `1e-5`
    /// and `1e16`). What a tool schema and a call's array, object, number, boolean and null
    /// arguments are written as, in a prompt and by the model.
    pub fn to_json(v: &Value) -> String {
        match v {
            Value::Array(a) => format!("[{}]", a.iter().map(to_json).collect::<Vec<_>>().join(", ")),
            Value::Object(o) => format!(
                "{{{}}}",
                o.iter()
                    .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), to_json(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Value::Number(n) if n.is_f64() => py_float(n.as_f64().unwrap_or_default()),
            other => other.to_string(),
        }
    }

    /// A float as Python's `repr` writes it: the shortest digits that give the value back, in
    /// positional notation for exponents from -4 to 15 and else as `d.ddde+XX` (two exponent
    /// digits at least).
    fn py_float(f: f64) -> String {
        // (Rust's `{:e}` has the same shortest digits: `1.2345e30`, `1e-5`.)
        let e = format!("{:e}", f.abs());
        let (mantissa, exp) = e.split_once('e').unwrap_or((e.as_str(), "0"));
        let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
        let exp: i32 = exp.parse().unwrap_or(0);
        let (n, point) = (digits.len() as i32, exp + 1);
        let body = if f == 0.0 {
            "0.0".to_string()
        } else if point <= -4 || point > 16 {
            let frac = if n > 1 { format!(".{}", &digits[1..]) } else { String::new() };
            format!("{}{frac}e{}{:02}", &digits[..1], if exp < 0 { '-' } else { '+' }, exp.abs())
        } else if point <= 0 {
            format!("0.{}{digits}", "0".repeat(-point as usize))
        } else if point >= n {
            format!("{digits}{}.0", "0".repeat((point - n) as usize))
        } else {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        };
        if f.is_sign_negative() { format!("-{body}") } else { body }
    }

    /// The encoder's own text of the tools block, before and after the schemas.
    pub(super) fn tools_block_frame(tags: &Tags) -> (String, &'static str) {
        let (b, i, p) = (tags.block, tags.invoke, tags.parameter);
        (
            format!(
                "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{DSML}{b}>\" block like the following:\n\n<{DSML}{b}>\n<{DSML}{i} name=\"$TOOL_NAME\">\n<{DSML}{p} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML}{p}>\n...\n</{DSML}{i}>\n<{DSML}{i} name=\"$TOOL_NAME2\">\n...\n</{DSML}{i}>\n</{DSML}{b}>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n"
            ),
            "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        )
    }

    /// The marker that opens the calls in a reply.
    pub const MARKER: &str = "<｜DSML｜tool_calls>";

    /// Every `<｜DSML｜invoke name="..">` with its `<｜DSML｜parameter name=".." string="true|false">
    /// ..</｜DSML｜parameter>` (string values as is, others as JSON).
    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        parse_calls_with(&V4, raw)
    }

    pub(super) fn parse_calls_with(tags: &Tags, raw: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        let marker = format!("<{DSML}{}>", tags.block);
        let Some((_, body)) = raw.split_once(marker.as_str()) else {
            return calls;
        };
        let open_inv = format!("<{DSML}{} name=\"", tags.invoke);
        let open_par = format!("<{DSML}{} name=\"", tags.parameter);
        let close_par = format!("</{DSML}{}>", tags.parameter);
        for inv in body.split(open_inv.as_str()).skip(1) {
            let Some((name, mut rest)) = inv.split_once("\">") else { continue };
            let mut arguments = Map::new();
            while let Some(i) = rest.find(open_par.as_str()) {
                rest = &rest[i + open_par.len()..];
                let Some((pname, r)) = rest.split_once('"') else { break };
                let Some(r) = r.strip_prefix(" string=\"") else { break };
                let Some((is_str, r)) = r.split_once("\">") else { break };
                let Some((value, r)) = r.split_once(close_par.as_str()) else {
                    break;
                };
                let v = if is_str == "true" {
                    Value::String(value.to_string())
                } else {
                    serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_string()))
                };
                arguments.insert(pname.to_string(), v);
                rest = r;
            }
            calls.push(ToolCall {
                name: name.to_string(),
                arguments,
            });
        }
        calls
    }

    /// Calls as the model writes them: one `<｜DSML｜tool_calls>` block (strings as is, other values
    /// as JSON, [`to_json`]).
    pub fn calls(calls: &[ToolCall]) -> String {
        calls_with(&V4, calls)
    }

    pub(super) fn calls_with(tags: &Tags, calls: &[ToolCall]) -> String {
        let mut s = String::new();
        calls_parts(tags, calls, &mut |_, text| s.push_str(text));
        s
    }

    /// What a piece of a rendered block of calls is.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum CallPart {
        /// The format's own text (the DSML tags).
        Markup,
        /// A tool's name.
        Name,
        /// The name or the value of an argument.
        Argument,
    }

    /// The block of calls in pieces, in order, each with what it is.
    pub(super) fn calls_parts(tags: &Tags, calls: &[ToolCall], out: &mut dyn FnMut(CallPart, &str)) {
        use CallPart::*;
        let (b, i, p) = (tags.block, tags.invoke, tags.parameter);
        out(Markup, &format!("\n\n<{DSML}{b}>\n"));
        for c in calls {
            out(Markup, &format!("<{DSML}{i} name=\""));
            out(Name, &c.name);
            out(Markup, "\">\n");
            for (k, v) in &c.arguments {
                let (is_str, text) = match v {
                    Value::String(t) => ("true", t.clone()),
                    other => ("false", to_json(other)),
                };
                out(Markup, &format!("<{DSML}{p} name=\""));
                out(Argument, k);
                out(Markup, &format!("\" string=\"{is_str}\">"));
                out(Argument, &text);
                out(Markup, &format!("</{DSML}{p}>\n"));
            }
            out(Markup, &format!("</{DSML}{i}>\n"));
        }
        out(Markup, &format!("</{DSML}{b}>"));
    }

    /// A tool result block (the results of one round are joined with blank lines in a user turn).
    pub fn response(r: &ToolResult) -> String {
        format!("<tool_result>{}</tool_result>", r.content)
    }
}

/// DeepSeek V4.1 (its `encoding.py`): V4's DSML with tag names that start with a space
/// (`<｜DSML｜ calls>`, `<｜DSML｜ invoke name="..">`, `<｜DSML｜ parameter ..>`).
pub mod deepseek41 {
    use super::deepseek::{
        CallPart, DSML, Tags, calls_parts, calls_with, parse_calls_with, tool_schemas, tools_block_frame, tools_block_with,
    };
    use super::*;
    use crate::prompt::Prompt;

    const V41: Tags = Tags {
        block: " calls",
        invoke: " invoke",
        parameter: " parameter",
    };

    pub fn tools_block(tools: &[ToolSpec]) -> String {
        tools_block_with(&V41, tools)
    }

    /// The marker that opens the calls in a reply.
    pub const MARKER: &str = "<｜DSML｜ calls>";

    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        parse_calls_with(&V41, raw)
    }

    pub fn calls(calls: &[ToolCall]) -> String {
        calls_with(&V41, calls)
    }

    /// The markers a reply can hold and be given back with (`_GROUNDING_TOKENS` of the encoder):
    /// control tokens in a past reply's text and in the names and values of its calls'
    /// arguments, where every other special token's spelling is text.
    pub const GROUNDING: [&str; 8] = [
        "<｜/polygon｜>",
        "<｜polygon｜>",
        "<｜/point｜>",
        "<｜point｜>",
        "<｜/box｜>",
        "<｜box｜>",
        "<｜/ref｜>",
        "<｜ref｜>",
    ];

    /// [`tools_block`] with its parts marked as the encoder's `render_tools` marks them: the
    /// `｜DSML｜`, `<think>` and `</think>` of its own text are control tokens, the schemas text.
    pub fn tools_block_prompt(tools: &[ToolSpec]) -> Prompt {
        let (head, tail) = tools_block_frame(&V41);
        let mut p = Prompt::new();
        p.push_marked(&head, &[DSML, "<think>", "</think>"]);
        p.push_literal(&tool_schemas(tools));
        p.push_marked(tail, &[DSML, "<think>", "</think>"]);
        p
    }

    /// [`calls`] with its parts marked as the encoder marks them: the tags' `｜DSML｜` are
    /// control tokens, a tool's name is text, and so are an argument's name and value but for
    /// the [`GROUNDING`] markers.
    pub fn calls_prompt(calls: &[ToolCall]) -> Prompt {
        let mut p = Prompt::new();
        calls_parts(&V41, calls, &mut |part, text| match part {
            CallPart::Markup => p.push_marked(text, &[DSML]),
            CallPart::Name => p.push_literal(text),
            CallPart::Argument => p.push_marked(text, &GROUNDING),
        });
        p
    }
}

// ---- Kimi K3 ------------------------------------------------------------------------------------

/// Kimi K3 / K3.1 (its `encoding_k3.py`, "XTML"): tags are `<|open|>name attr="value"<|sep|>`
/// and `<|close|>name<|sep|>`. Tools are declared as compact JSON with sorted keys in a system
/// message of type `tool-declare`; a reply calls them, after its response, in
/// `<|open|>tools<|sep|>`: one `call tool="NAME" index="N"` per call holding an `argument
/// key="K" type="T"` per argument (strings as they are, other values as JSON).
pub mod kimi {
    use super::*;

    pub const OPEN: &str = "<|open|>";
    pub const CLOSE: &str = "<|close|>";
    pub const SEP: &str = "<|sep|>";
    pub const END_OF_MSG: &str = "<|end_of_msg|>";

    fn escape_attr(v: &str) -> String {
        v.replace('&', "&amp;").replace('"', "&quot;")
    }

    fn unescape_attr(v: &str) -> String {
        v.replace("&quot;", "\"").replace("&amp;", "&")
    }

    /// `<|open|>tag k="v" ...<|sep|>`.
    pub fn open(tag: &str, attrs: &[(&str, &str)]) -> String {
        let mut s = format!("{OPEN}{tag}");
        for (k, v) in attrs {
            s.push_str(&format!(" {k}=\"{}\"", escape_attr(v)));
        }
        s.push_str(SEP);
        s
    }

    /// `<|close|>tag<|sep|>`.
    pub fn close(tag: &str) -> String {
        format!("{CLOSE}{tag}{SEP}")
    }

    /// A whole message: `open("message", attrs)`, the content, the closing tag and the end token.
    pub fn message(attrs: &[(&str, &str)], content: &str) -> String {
        format!("{}{content}{}{END_OF_MSG}", open("message", attrs), close("message"))
    }

    /// `v` with the keys of every object sorted (the encoder's `deep_sort_dict`).
    fn sorted(v: &Value) -> Value {
        match v {
            Value::Object(o) => {
                let mut keys: Vec<&String> = o.keys().collect();
                keys.sort();
                Value::Object(keys.into_iter().map(|k| (k.clone(), sorted(&o[k]))).collect())
            }
            Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
            other => other.clone(),
        }
    }

    /// The `tool-declare` system message that opens a conversation with tools.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        let list: Vec<Value> = tools
            .iter()
            .map(
                |t| json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } }),
            )
            .collect();
        let body = format!(
            "# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n{}\n```",
            sorted(&Value::Array(list))
        );
        message(&[("role", "system"), ("type", "tool-declare")], &body)
    }

    fn type_of(v: &Value) -> &'static str {
        match v {
            Value::Bool(_) => "boolean",
            Value::Null => "null",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Object(_) => "object",
            Value::Array(_) => "array",
        }
    }

    /// The `tools` block of a reply.
    pub fn calls(calls: &[ToolCall]) -> String {
        let mut s = open("tools", &[]);
        for (i, c) in calls.iter().enumerate() {
            s.push_str(&open("call", &[("tool", &c.name), ("index", &(i + 1).to_string())]));
            for (k, v) in &c.arguments {
                s.push_str(&open("argument", &[("key", k), ("type", type_of(v))]));
                match v {
                    Value::String(t) => s.push_str(t),
                    other => s.push_str(&qwen::py_json(other)),
                }
                s.push_str(&close("argument"));
            }
            s.push_str(&close("call"));
        }
        s.push_str(&close("tools"));
        s
    }

    /// The value of attribute `key` in the text of an opening tag.
    fn attr(tag: &str, key: &str) -> Option<String> {
        let at = tag.find(&format!(" {key}=\""))? + key.len() + 3;
        Some(unescape_attr(&tag[at..at + tag[at..].find('"')?]))
    }

    /// The calls of a reply's `tools` block: every `call` with its `argument`s (a `string`
    /// argument as its text, the others as the JSON they hold, or their text when that does not
    /// parse), or the object of a `json` block.
    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        let mut out = Vec::new();
        let Some((_, block)) = raw.split_once(&open("tools", &[])) else {
            return out;
        };
        let block = block.split(&close("tools")).next().unwrap_or(block);
        for call in block.split(&format!("{OPEN}call ")).skip(1) {
            let Some((head, body)) = call.split_once(SEP) else { continue };
            let Some(name) = attr(&format!(" {head}"), "tool") else { continue };
            let body = body.split(&close("call")).next().unwrap_or(body);
            let mut arguments = Map::new();
            if let Some((_, j)) = body.split_once(&format!("{OPEN}json ")) {
                let j = j.split_once(SEP).map_or(j, |x| x.1);
                let j = j.split(&close("json")).next().unwrap_or(j);
                if let Ok(Value::Object(o)) = serde_json::from_str::<Value>(j) {
                    arguments = o;
                }
            }
            for arg in body.split(&format!("{OPEN}argument ")).skip(1) {
                let Some((head, value)) = arg.split_once(SEP) else { continue };
                let head = format!(" {head}");
                let Some(key) = attr(&head, "key") else { continue };
                let value = value.split(&close("argument")).next().unwrap_or(value);
                let v = match attr(&head, "type").as_deref() {
                    Some("string") | None => Value::String(value.to_string()),
                    Some(_) => serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_string())),
                };
                arguments.insert(key, v);
            }
            out.push(ToolCall { name, arguments });
        }
        out
    }
}

// ---- MiniMax M2 / M3 ----------------------------------------------------------------------------

pub mod minimax {
    use super::*;

    /// The marker that opens the calls in a reply.
    pub const MARKER: &str = "<minimax:tool_call>";
    const END: &str = "</minimax:tool_call>";

    /// The "# Tools" section the MiniMax template appends to the system turn: one
    /// `<tool>{function JSON}</tool>` per tool, then the call syntax.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        let mut s = String::from(
            "\n\n# Tools\nYou may call one or more tools to assist with the user query.\nHere are the tools available in JSONSchema format:\n\n<tools>\n",
        );
        for t in tools {
            let f = json!({ "name": t.name, "description": t.description, "parameters": t.parameters });
            s.push_str(&format!("<tool>{}</tool>\n", qwen::py_json(&f)));
        }
        s.push_str("</tools>\n\nWhen making tool calls, use XML format to invoke tools and pass parameters:\n\n");
        s.push_str(MARKER);
        s.push_str("\n<invoke name=\"tool-name-1\">\n<parameter name=\"param-key-1\">param-value-1</parameter>\n<parameter name=\"param-key-2\">param-value-2</parameter>\n...\n</invoke>\n");
        s.push_str(END);
        s
    }

    /// Every `<invoke name="..">` with its `<parameter name="..">..</parameter>` inside
    /// `<minimax:tool_call>` blocks. Values are JSON when they parse as JSON (other than a bare
    /// string), strings otherwise (the template writes strings as is, other values as JSON).
    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for block in raw.split(MARKER).skip(1) {
            let block = block.split(END).next().unwrap_or(block);
            for inv in block.split("<invoke name=\"").skip(1) {
                let Some((name, mut rest)) = inv.split_once("\">") else { continue };
                rest = rest.split("</invoke>").next().unwrap_or(rest);
                let mut arguments = Map::new();
                while let Some(i) = rest.find("<parameter name=\"") {
                    rest = &rest[i + "<parameter name=\"".len()..];
                    let Some((key, r)) = rest.split_once("\">") else { break };
                    let (value, r) = r.split_once("</parameter>").unwrap_or((r, ""));
                    let v = value.trim_matches('\n');
                    let parsed = serde_json::from_str::<Value>(v.trim()).ok().filter(|j| !j.is_string());
                    arguments.insert(key.to_string(), parsed.unwrap_or_else(|| Value::String(v.to_string())));
                    rest = r;
                }
                if !name.is_empty() {
                    calls.push(ToolCall {
                        name: name.to_string(),
                        arguments,
                    });
                }
            }
        }
        calls
    }

    /// Calls as the template renders them after a reply's text.
    pub fn calls(calls: &[ToolCall]) -> String {
        let mut s = format!("\n{MARKER}\n");
        for c in calls {
            s.push_str(&format!("<invoke name=\"{}\">\n", c.name));
            for (k, v) in &c.arguments {
                let text = match v {
                    Value::String(t) => t.clone(),
                    other => qwen::py_json(other),
                };
                s.push_str(&format!("<parameter name=\"{k}\">{text}</parameter>\n"));
            }
            s.push_str("</invoke>\n");
        }
        s.push_str(END);
        s
    }
}

/// MiniMax M3 / M3.1: every tag of a call is preceded by the `]<]minimax[>[` token; arguments are
/// elements named after them, objects and arrays expanded into nested elements (`<item>` per
/// array entry), scalars as text (booleans as JSON).
pub mod minimax3 {
    use super::*;

    pub const NS: &str = "]<]minimax[>[";

    /// The tools section of the developer turn.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        let mut s = String::from(
            "\n\n# Tools\nYou may call one or more tools to assist with the user query.\nHere are the tools available in JSONSchema format:\n\n<tools>\n",
        );
        for t in tools {
            let f = json!({ "name": t.name, "description": t.description, "parameters": t.parameters });
            s.push_str(&format!("<tool>{}</tool>\n", qwen::py_json(&f)));
        }
        s.push_str("</tools>\n\n");
        s.push_str(&format!(
            "To call tools, wrap all invocations in a single {NS}<tool_call>{NS}</tool_call> block. Parameter values containing nested objects or arrays are recursively expanded into XML elements. Example:\n\n{NS}<tool_call>\n{NS}<invoke name=\"tool-name-1\">{NS}<param-1>value-1{NS}</param-1>{NS}<param-2>{NS}<item>{NS}<key-a>val-a{NS}</key-a>{NS}<key-b>val-b{NS}</key-b>{NS}</item>{NS}</param-2>{NS}</invoke>\n{NS}<invoke name=\"tool-name-2\">{NS}<param-1>value-1{NS}</param-1>{NS}</invoke>\n{NS}</tool_call>"
        ));
        s
    }

    /// A value as the template's `to_xml` writes it.
    fn to_xml(v: &Value, out: &mut String) {
        match v {
            Value::Object(o) => {
                for (k, v) in o.iter().filter(|(_, v)| !v.is_null()) {
                    out.push_str(&format!("{NS}<{k}>"));
                    to_xml(v, out);
                    out.push_str(&format!("{NS}</{k}>"));
                }
            }
            Value::Array(a) => {
                for v in a {
                    out.push_str(&format!("{NS}<item>"));
                    to_xml(v, out);
                    out.push_str(&format!("{NS}</item>"));
                }
            }
            Value::Null => {}
            Value::String(s) => out.push_str(s),
            other => out.push_str(&other.to_string()),
        }
    }

    /// Calls as the template renders them after a reply's text.
    pub fn calls(calls: &[ToolCall]) -> String {
        let mut s = format!("{NS}<tool_call>\n");
        for c in calls {
            s.push_str(&format!("{NS}<invoke name=\"{}\">", c.name));
            for (k, v) in c.arguments.iter().filter(|(_, v)| !v.is_null()) {
                s.push_str(&format!("{NS}<{k}>"));
                to_xml(v, &mut s);
                s.push_str(&format!("{NS}</{k}>"));
            }
            s.push_str(&format!("{NS}</invoke>\n"));
        }
        s.push_str(&format!("{NS}</tool_call>"));
        s
    }

    /// The children of an element body (after the `NS` markers were removed): `(name, body)`
    /// pairs, or None when the body is text.
    fn children(mut body: &str) -> Option<Vec<(&str, &str)>> {
        let mut out = Vec::new();
        loop {
            let b = body.trim_start_matches(['\n', ' ']);
            if b.is_empty() {
                return (!out.is_empty()).then_some(out);
            }
            let rest = b.strip_prefix('<')?;
            let (name, rest) = rest.split_once('>')?;
            if name.is_empty() || name.starts_with('/') || name.contains(' ') {
                return None;
            }
            // The matching close tag, skipping nested elements of the same name.
            let (open, close) = (format!("<{name}>"), format!("</{name}>"));
            let (mut depth, mut i) = (1usize, 0usize);
            loop {
                let c = rest[i..].find(&close)? + i;
                depth += rest[i..c].matches(&open).count();
                depth -= 1;
                if depth == 0 {
                    out.push((name, &rest[..c]));
                    body = &rest[c + close.len()..];
                    break;
                }
                i = c + close.len();
            }
        }
    }

    fn value(body: &str) -> Value {
        match children(body) {
            Some(ch) if ch.iter().all(|(n, _)| *n == "item") => Value::Array(ch.into_iter().map(|(_, b)| value(b)).collect()),
            Some(ch) => Value::Object(ch.into_iter().map(|(n, b)| (n.to_string(), value(b))).collect()),
            None => serde_json::from_str::<Value>(body.trim())
                .ok()
                .filter(|j| !j.is_string() && !j.is_object() && !j.is_array())
                .unwrap_or_else(|| Value::String(body.to_string())),
        }
    }

    /// Every `<invoke name="..">` in `<tool_call>` blocks.
    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        let text = raw.replace(NS, "");
        let mut calls = Vec::new();
        for block in text.split("<tool_call>").skip(1) {
            let block = block.split("</tool_call>").next().unwrap_or(block);
            for inv in block.split("<invoke name=\"").skip(1) {
                let Some((name, rest)) = inv.split_once("\">") else { continue };
                let body = rest.split("</invoke>").next().unwrap_or(rest);
                let arguments = match value(body) {
                    Value::Object(o) => o,
                    _ => Map::new(),
                };
                if !name.is_empty() {
                    calls.push(ToolCall {
                        name: name.to_string(),
                        arguments,
                    });
                }
            }
        }
        calls
    }
}

/// MiniMax-M1: tools as JSON lines in a `tool_setting` system turn, calls as JSON lines in
/// `<tool_calls>`; MiniMax-Text-01: one `function_setting` turn per tool, calls as
/// `<function_call>` followed by a TypeScript block `functions.NAME({json})`.
pub mod minimax01 {
    use super::*;

    /// The `tool_setting` turn of MiniMax-M1's template (whose `''name''` renders unquoted).
    pub fn m1_tools_turn(tools: &[ToolSpec]) -> String {
        let mut s = String::from("<beginning_of_sentence>system tool_setting=tools\nYou are provided with these tools:\n<tools>\n");
        for t in tools {
            let v = json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } });
            s.push_str(&qwen::py_json(&v));
            s.push('\n');
        }
        s.push_str("</tools>\n\nIf you need to call tools, please respond with <tool_calls></tool_calls> XML tags, and provide tool-name and json-object of arguments, following the format below:\n<tool_calls>\n{name: <tool-name-1>, arguments: <args-json-object-1>}\n...\n</tool_calls><end_of_sentence>\n");
        s
    }

    /// The `function_setting` turns of MiniMax-Text-01's template.
    pub fn text01_tools_turns(tools: &[ToolSpec]) -> String {
        tools
            .iter()
            .map(|t| {
                let v =
                    json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } });
                format!(
                    "<beginning_of_sentence>system function_setting=functions\n{}<end_of_sentence>\n",
                    qwen::py_json(&v)
                )
            })
            .collect()
    }

    fn call_of(v: &Value) -> Option<ToolCall> {
        let o = v.as_object()?;
        let name = o.get("name")?.as_str()?.to_string();
        let arguments = match o.get("arguments") {
            Some(Value::Object(a)) => a.clone(),
            Some(Value::String(a)) => serde_json::from_str(a).unwrap_or_default(),
            _ => Map::new(),
        };
        Some(ToolCall { name, arguments })
    }

    /// M1: one JSON object per line inside `<tool_calls>`.
    pub fn parse_m1(raw: &str) -> Vec<ToolCall> {
        raw.split("<tool_calls>")
            .skip(1)
            .flat_map(|b| {
                b.split("</tool_calls>")
                    .next()
                    .unwrap_or(b)
                    .lines()
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .filter_map(|l| serde_json::from_str::<Value>(l.trim()).ok().as_ref().and_then(call_of))
            .collect()
    }

    pub fn m1_calls(calls: &[ToolCall]) -> String {
        let lines: Vec<String> = calls
            .iter()
            .map(|c| qwen::py_json(&json!({ "name": c.name, "arguments": Value::Object(c.arguments.clone()) })))
            .collect();
        format!("<tool_calls>\n{}\n</tool_calls>", lines.join("\n"))
    }

    /// Text-01: `functions.NAME({json})` lines in TypeScript blocks after `<function_call>`.
    pub fn parse_text01(raw: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for part in raw.split("<function_call>").skip(1) {
            for line in part.lines() {
                let Some(rest) = line.trim().strip_prefix("functions.") else {
                    continue;
                };
                let Some((name, args)) = rest.split_once('(') else { continue };
                let args = args.trim_end().strip_suffix(')').unwrap_or(args);
                let arguments = serde_json::from_str::<Value>(args)
                    .ok()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();
                calls.push(ToolCall {
                    name: name.to_string(),
                    arguments,
                });
            }
        }
        calls
    }

    pub fn text01_calls(calls: &[ToolCall]) -> String {
        let lines: Vec<String> = calls
            .iter()
            .map(|c| format!("functions.{}({})", c.name, qwen::py_json(&Value::Object(c.arguments.clone()))))
            .collect();
        format!("<function_call>```typescript\n{}\n```", lines.join("\n"))
    }
}

// ---- Qwen 3.5 / 3.8 -----------------------------------------------------------------------------

pub mod qwen {
    use super::*;

    /// JSON as Python's `json.dumps` writes it (", " and ": " separators, keys in order, non-ASCII
    /// kept): what chat templates produce with `tojson`.
    pub fn py_json(v: &Value) -> String {
        match v {
            Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
            Value::Object(o) => format!(
                "{{{}}}",
                o.iter()
                    .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), py_json(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            other => other.to_string(),
        }
    }

    /// How the Qwen3.5 and Qwen3-Coder templates ask for calls, after their `<tools>` block.
    const CALL_FORMAT: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

    /// Qwen3-Coder's system prompt when tools are given without one.
    pub const CODER_SYSTEM: &str = "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.";

    /// Qwen3-Coder's tools block: each tool in XML (`<function>`, its `<name>`, `<description>`,
    /// `<parameters>` with a `<parameter>` per property, the schema's other keys as `<KEY>`
    /// elements), then the call format of [`tools_block`].
    pub fn tools_block_coder(tools: &[ToolSpec]) -> String {
        // The template's `render_extra_keys`: objects and arrays as JSON, other values as Python
        // prints them.
        fn extra(s: &mut String, v: &Value, handled: &[&str]) {
            let Some(o) = v.as_object() else { return };
            for (k, v) in o.iter().filter(|(k, _)| !handled.contains(&k.as_str())) {
                s.push_str(&format!("\n<{k}>{}</{k}>", py_str(v)));
            }
        }
        let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tools {
            s.push_str(&format!("\n<function>\n<name>{}</name>", t.name));
            s.push_str(&format!("\n<description>{}</description>", t.description.trim()));
            s.push_str("\n<parameters>");
            if let Some(props) = t.parameters.get("properties").and_then(Value::as_object) {
                for (name, f) in props {
                    s.push_str(&format!("\n<parameter>\n<name>{name}</name>"));
                    if let Some(ty) = f.get("type") {
                        s.push_str(&format!("\n<type>{}</type>", py_str(ty)));
                    }
                    if let Some(d) = f.get("description") {
                        s.push_str(&format!("\n<description>{}</description>", py_str(d).trim()));
                    }
                    extra(&mut s, f, &["name", "type", "description"]);
                    s.push_str("\n</parameter>");
                }
            }
            extra(&mut s, &t.parameters, &["type", "properties"]);
            s.push_str("\n</parameters>");
            s.push_str("\n</function>");
        }
        s.push_str("\n</tools>");
        s.push_str(CALL_FORMAT);
        s
    }

    /// A value as the templates' `| string` (Python's `str`) writes it, objects and arrays as
    /// their `tojson`.
    fn py_str(v: &Value) -> String {
        match v {
            Value::String(t) => t.clone(),
            Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            Value::Null => "None".to_string(),
            Value::Number(n) => n.to_string(),
            other => py_json(other),
        }
    }

    /// The system-prompt block the Qwen template inserts when tools are given.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        tools_block_as(tools, true)
    }

    /// Granite 4's block: [`tools_block`] with each tool as its bare function object (`{"name":
    /// ..., "description": ..., "parameters": ...}`, no `{"type": "function", ...}` around it).
    pub fn tools_block_bare(tools: &[ToolSpec]) -> String {
        tools_block_as(tools, false)
    }

    fn tools_block_as(tools: &[ToolSpec], wrapped: bool) -> String {
        let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tools {
            let f = json!({ "name": t.name, "description": t.description, "parameters": t.parameters });
            let v = if wrapped { json!({ "type": "function", "function": f }) } else { f };
            s.push('\n');
            s.push_str(&py_json(&v));
        }
        s.push_str("\n</tools>");
        s.push_str(CALL_FORMAT);
        s
    }

    /// Qwen3's tools block: JSON signatures, and calls answered as JSON objects.
    pub fn tools_block_json(tools: &[ToolSpec]) -> String {
        let mut s = String::from(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>",
        );
        for t in tools {
            let v = json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } });
            s.push('\n');
            s.push_str(&py_json(&v));
        }
        s.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        s
    }

    /// Qwen4's tools block (`encoding_qwen4.py`, `_render_tools_block`): the JSON signatures one
    /// per line, then the call format with placeholders.
    pub fn tools_block_qwen4(tools: &[ToolSpec]) -> String {
        let mut s = String::from(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tools {
            let v = json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } });
            s.push_str(&py_json(&v));
            s.push('\n');
        }
        s.push_str(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
        );
        s
    }

    /// A call as Qwen4 writes it (`encoding_qwen4.py`, `_tool_call_segments`): [`call`]'s XML,
    /// values other than strings as Python's `json.dumps` writes them.
    pub fn call_qwen4(c: &ToolCall) -> String {
        let mut s = format!("<tool_call>\n<function={}>\n", c.name);
        for (k, v) in &c.arguments {
            let text = match v {
                Value::String(t) => t.clone(),
                other => py_json(other),
            };
            s.push_str(&format!("<parameter={k}>\n{text}\n</parameter>\n"));
        }
        s.push_str("</function>\n</tool_call>");
        s
    }

    /// A call as Qwen 3.5 / 3.8 write it (`<tool_call>` with `<function=...>` and one
    /// `<parameter=...>` per argument: strings as is, other values as JSON), or with `json` as
    /// Qwen3 writes it (`{"name": ..., "arguments": {...}}`).
    pub fn call(c: &ToolCall, json: bool) -> String {
        if json {
            let v = json!({ "name": c.name, "arguments": Value::Object(c.arguments.clone()) });
            return format!("<tool_call>\n{}\n</tool_call>", py_json(&v));
        }
        let mut s = format!("<tool_call>\n<function={}>\n", c.name);
        for (k, v) in &c.arguments {
            let text = match v {
                Value::String(t) => t.clone(),
                other => other.to_string(),
            };
            s.push_str(&format!("<parameter={k}>\n{text}\n</parameter>\n"));
        }
        s.push_str("</function>\n</tool_call>");
        s
    }

    /// Every `<tool_call><function=NAME><parameter=K>V</parameter>...</function></tool_call>`, or
    /// (Qwen3) `<tool_call>{"name": NAME, "arguments": {...}}</tool_call>`.
    /// Parameter values are JSON when they parse as JSON, strings otherwise (as the template writes).
    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        parse_calls_for(raw, &[])
    }

    /// [`parse_calls`] with the declared tools: a parameter whose schema says `"type": "string"`
    /// stays the string the model wrote, also when it reads as JSON (`42`, `true`, `null`).
    pub fn parse_calls_for(raw: &str, tools: &[ToolSpec]) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        let mut rest = raw;
        while let Some(start) = rest.find("<tool_call>") {
            let body = &rest[start + "<tool_call>".len()..];
            let end = body.find("</tool_call>").unwrap_or(body.len());
            let block = &body[..end];
            if let Ok(Value::Object(o)) = serde_json::from_str::<Value>(block.trim()) {
                let name = o.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
                let arguments = match o.get("arguments") {
                    Some(Value::Object(a)) => a.clone(),
                    // Some models write the arguments as a JSON string.
                    Some(Value::String(a)) => serde_json::from_str(a).unwrap_or_default(),
                    _ => Map::new(),
                };
                if !name.is_empty() {
                    calls.push(ToolCall { name, arguments });
                }
            } else if let Some(f) = block.find("<function=") {
                let after = &block[f + "<function=".len()..];
                let name_end = after.find('>').unwrap_or(after.len());
                let name = after[..name_end].trim().to_string();
                let mut arguments = Map::new();
                let mut params = &after[name_end.min(after.len())..];
                while let Some(ps) = params.find("<parameter=") {
                    let a = &params[ps + "<parameter=".len()..];
                    let ke = a.find('>').unwrap_or(a.len());
                    let key = a[..ke].trim().to_string();
                    let v = &a[(ke + 1).min(a.len())..];
                    let ve = v.find("</parameter>").unwrap_or(v.len());
                    let raw_v = v[..ve].trim_matches('\n');
                    let value = bare_argument(tools, &name, &key, raw_v, false);
                    arguments.insert(key, value);
                    params = &v[ve.min(v.len())..];
                }
                if !name.is_empty() {
                    calls.push(ToolCall { name, arguments });
                }
            }
            rest = &body[end..];
        }
        calls
    }
}

// ---- Llama 3.x ----------------------------------------------------------------------------------

/// Llama 3.1 / 3.2 / 3.3 (the `chat_template` of their `tokenizer_config.json`): the tools as JSON
/// (`{"type": "function", "function": {...}}`, indented by 4) after instructions at the start of
/// the first user message (`tools_in_user_message`, true by default); a call is a bare JSON
/// object, `{"name": NAME, "parameters": {...}}`; a result is an `ipython` turn of its content as
/// a JSON string. The model may open its calls with `<|python_tag|>` (then also a built-in tool's
/// `brave_search.call(query="...")`), write `"arguments"` for `"parameters"`, or write several
/// calls apart by `;` or line breaks.
pub mod llama {
    use super::*;

    /// The special token a call may open with (Llama 3.1's built-in tools and code).
    pub const PYTHON_TAG: &str = "<|python_tag|>";

    /// JSON as Python's `json.dumps(v, indent=4, ensure_ascii=False)` writes it (the template's
    /// `tojson(indent=4)`).
    pub fn json_indented(v: &Value) -> String {
        let mut out = Vec::new();
        let mut ser = serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(b"    "));
        // (A `Value` always serializes, to UTF-8.)
        let _ = v.serialize(&mut ser);
        String::from_utf8(out).unwrap_or_default()
    }

    /// What the template puts before the first user message's text when tools are declared.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        let mut s = String::from(
            "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n",
        );
        for t in tools {
            let v = json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } });
            s.push_str(&json_indented(&v));
            s.push_str("\n\n");
        }
        s
    }

    /// A call as the template writes a past one: `{"name": "NAME", "parameters": {...}}`.
    pub fn call(c: &ToolCall) -> String {
        format!(
            "{{\"name\": \"{}\", \"parameters\": {}}}",
            c.name,
            qwen::py_json(&Value::Object(c.arguments.clone()))
        )
    }

    /// A result as the template writes it: its content as a JSON string (a string is iterable
    /// to Jinja, so `tojson` takes it).
    pub fn response(r: &ToolResult) -> String {
        Value::String(r.content.clone()).to_string()
    }

    /// Where a reply's text holds the start of its calls ([`call_start`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum CallStart {
        /// A call starts at this byte: `{"name": "NAME"` with a name that is declared.
        At(usize),
        /// What starts at this byte may start a call (the text ends before it can tell).
        Maybe(usize),
    }

    /// The first JSON object of `text` that opens as a call, `{"name": "NAME"`, of one of
    /// `names` (any name when None), or the one the text ends in before it can tell. Its start
    /// may be anywhere: after text on the same line too.
    pub fn call_start(text: &str, names: Option<&[String]>) -> Option<CallStart> {
        for (i, _) in text.match_indices('{') {
            match head(&text[i..], names) {
                Some(true) => return Some(CallStart::At(i)),
                None => return Some(CallStart::Maybe(i)),
                Some(false) => {}
            }
        }
        None
    }

    /// Whether `s` (from a `{`) opens a call: Some(true) or Some(false), None while it cannot tell.
    fn head(s: &str, names: Option<&[String]>) -> Option<bool> {
        let b = s.as_bytes();
        let mut i = 1;
        let ws = |i: &mut usize| {
            while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\t' | b'\r') {
                *i += 1;
            }
        };
        ws(&mut i);
        for &c in b"\"name\"" {
            if i == b.len() {
                return None;
            }
            if b[i] != c {
                return Some(false);
            }
            i += 1;
        }
        for &c in b":\"" {
            ws(&mut i);
            if i == b.len() {
                return None;
            }
            if b[i] != c {
                return Some(false);
            }
            i += 1;
        }
        let start = i;
        while i < b.len() && b[i] != b'"' {
            if b[i] == b'\\' {
                return Some(false);
            }
            i += 1;
        }
        let name = &s[start..i];
        let declared = |f: &dyn Fn(&String) -> bool| names.is_none_or(|n| n.iter().any(f));
        if i == b.len() {
            return if declared(&|t| t.starts_with(name)) { None } else { Some(false) };
        }
        Some(!name.is_empty() && declared(&|t| t == name))
    }

    /// The calls of a reply (decoded with its special tokens): from `<|python_tag|>`, or from
    /// the first JSON object that opens as a call ([`call_start`]), whichever comes first. Any
    /// tool name is taken.
    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        parse_with(raw, None)
    }

    /// [`parse_calls`] where a call outside `<|python_tag|>` must start with a declared tool's
    /// name (a JSON answer such as `{"name": "Ada"}` is text). No tools: any name.
    pub fn parse_calls_for(raw: &str, tools: &[ToolSpec]) -> Vec<ToolCall> {
        let names: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
        parse_with(raw, (!names.is_empty()).then_some(&names[..]))
    }

    fn parse_with(raw: &str, names: Option<&[String]>) -> Vec<ToolCall> {
        let tag = raw.find(PYTHON_TAG);
        let json = match call_start(raw, names) {
            Some(CallStart::At(i)) => Some(i),
            _ => None,
        };
        match (tag, json) {
            (Some(t), j) if j.is_none_or(|j| t < j) => calls_from(&raw[t + PYTHON_TAG.len()..], true),
            (_, Some(j)) => calls_from(&raw[j..], false),
            _ => Vec::new(),
        }
    }

    /// The calls `s` starts with, one after the other (apart by `;`, white space or another
    /// `<|python_tag|>`); with `tagged` (after `<|python_tag|>`) also built-in tools' calls.
    pub fn calls_from(mut s: &str, tagged: bool) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        loop {
            s = s.trim_start_matches(|c: char| c.is_whitespace() || c == ';');
            if let Some(rest) = s.strip_prefix(PYTHON_TAG) {
                s = rest;
                continue;
            }
            if s.starts_with('{') {
                let mut values = serde_json::Deserializer::from_str(s).into_iter::<Value>();
                let Some(Ok(Value::Object(o))) = values.next() else { break };
                s = &s[values.byte_offset()..];
                let name = o.get("name").and_then(Value::as_str).unwrap_or_default();
                let arguments = match o.get("parameters").or_else(|| o.get("arguments")) {
                    Some(Value::Object(a)) => a.clone(),
                    // (Arguments written as a JSON string.)
                    Some(Value::String(a)) => serde_json::from_str(a).unwrap_or_default(),
                    _ => Map::new(),
                };
                if !name.is_empty() {
                    calls.push(ToolCall::new(name, arguments));
                }
            } else if let Some((call, rest)) = tagged.then(|| builtin(s)).flatten() {
                calls.push(call);
                s = rest;
            } else {
                break;
            }
        }
        calls
    }

    /// A built-in tool's call, `NAME.call(KEY="VALUE", ...)` (Llama 3.1's `brave_search`,
    /// `wolfram_alpha`), and the text after it.
    fn builtin(s: &str) -> Option<(ToolCall, &str)> {
        let ident = |s: &str| {
            let n = s.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(s.len());
            (n > 0 && !s.as_bytes()[0].is_ascii_digit()).then_some(n)
        };
        let n = ident(s)?;
        let name = &s[..n];
        let mut rest = s[n..].strip_prefix(".call(")?;
        let mut arguments = Map::new();
        loop {
            rest = rest.trim_start_matches([' ', ',', '\n']);
            if let Some(r) = rest.strip_prefix(')') {
                return Some((ToolCall::new(name, arguments), r));
            }
            let k = ident(rest)?;
            let key = rest[..k].to_string();
            rest = rest[k..].trim_start().strip_prefix('=')?.trim_start();
            let value;
            if let Some(q) = rest.chars().next().filter(|&c| c == '"' || c == '\'') {
                // A quoted string, up to the same quote not escaped.
                let body = &rest[1..];
                let mut end = None;
                let mut escaped = false;
                for (i, c) in body.char_indices() {
                    if escaped {
                        escaped = false;
                    } else if c == '\\' {
                        escaped = true;
                    } else if c == q {
                        end = Some(i);
                        break;
                    }
                }
                let end = end?;
                let text = &body[..end];
                value = serde_json::from_str::<Value>(&format!("\"{text}\""))
                    .ok()
                    .filter(Value::is_string)
                    .unwrap_or_else(|| Value::String(text.to_string()));
                rest = &body[end + 1..];
            } else {
                let end = rest.find([',', ')']).unwrap_or(rest.len());
                let text = rest[..end].trim();
                value = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()));
                rest = &rest[end..];
            }
            arguments.insert(key, value);
        }
    }
}

// ---- MiniCPM5 -----------------------------------------------------------------------------------

/// MiniCPM5: JSON signatures inside `<tools>` in the system turn; calls as
/// `<function name="NAME"><param name="KEY">VALUE</param>...</function>` (`<function`, `</function>`,
/// `<param` and `</param>` are tokens of the vocabulary), strings bare and other values as JSON, a
/// value holding `<`, `&` or a line break inside `<![CDATA[...]]>`.
pub mod minicpm {
    use super::*;

    /// The token that opens a call.
    pub const MARKER: &str = "<function";

    /// The template's `tool_definitions`: the tools, then its usage guidelines.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        let mut s = String::from("# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        for t in tools {
            let v = json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } });
            s.push('\n');
            s.push_str(&qwen::py_json(&v));
        }
        s.push_str("\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>");
        s
    }

    /// A call as the template renders it.
    pub fn call(c: &ToolCall) -> String {
        let mut s = format!("<function name=\"{}\">", c.name);
        for (k, v) in &c.arguments {
            let text = match v {
                Value::String(t) => t.clone(),
                other => qwen::py_json(other),
            };
            s.push_str(&format!("<param name=\"{k}\">"));
            if text.contains(['<', '&', '\n']) {
                s.push_str(&format!("<![CDATA[{text}]]>"));
            } else {
                s.push_str(&text);
            }
            s.push_str("</param>");
        }
        s.push_str("</function>");
        s
    }

    /// Every `<function name="..">` call with its `<param name="..">` values (CDATA unwrapped).
    /// Values are JSON when they parse as JSON (other than a bare string) and the tool does not
    /// declare the parameter a string; strings otherwise.
    pub fn parse_calls_for(raw: &str, tools: &[ToolSpec]) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for block in raw.split("<function name=\"").skip(1) {
            let Some((name, rest)) = block.split_once("\">") else { continue };
            let mut rest = rest.split("</function>").next().unwrap_or(rest);
            let mut arguments = Map::new();
            while let Some(i) = rest.find("<param name=\"") {
                rest = &rest[i + "<param name=\"".len()..];
                let Some((key, r)) = rest.split_once("\">") else { break };
                // A CDATA value may hold `</param>` itself.
                let (value, r) = match r.strip_prefix("<![CDATA[").and_then(|c| c.split_once("]]>")) {
                    Some((v, after)) => (v, after.split_once("</param>").map_or("", |a| a.1)),
                    None => r.split_once("</param>").unwrap_or((r, "")),
                };
                arguments.insert(key.to_string(), bare_argument(tools, name, key, value, false));
                rest = r;
            }
            if !name.is_empty() {
                calls.push(ToolCall {
                    name: name.to_string(),
                    arguments,
                });
            }
        }
        calls
    }
}

// ---- GLM-5.3 ------------------------------------------------------------------------------------

/// GLM-5.3 / GLM-5.3-Flash: JSON declarations inside `<tools>` in a system turn of their own;
/// calls as `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` (each
/// tag a token of the vocabulary), strings bare and other values as JSON.
pub mod glm {
    use super::*;

    /// The marker that opens a call in a reply.
    pub const MARKER: &str = "<tool_call>";
    const END: &str = "</tool_call>";

    /// The tools turn the template writes after the reasoning-effort line.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        let mut s = String::from(
            "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tools {
            s.push_str(&format!(
                "{{\"name\": {}, \"description\": {}, \"parameters\": {}}}\n",
                qwen::py_json(&Value::String(t.name.clone())),
                qwen::py_json(&Value::String(t.description.clone())),
                qwen::py_json(&t.parameters)
            ));
        }
        s.push_str("</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>");
        s
    }

    /// Every `<tool_call>` of a reply. Values are JSON when they parse as JSON (other than a bare
    /// string), strings otherwise; a parameter declared `"type": "string"` in `tools` stays the
    /// string the model wrote.
    pub fn parse_calls_for(raw: &str, tools: &[ToolSpec]) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for block in raw.split(MARKER).skip(1) {
            let block = block.split(END).next().unwrap_or(block);
            let (name, mut rest) = match block.find("<arg_key>") {
                Some(i) => (block[..i].trim(), &block[i..]),
                None => (block.trim(), ""),
            };
            let mut arguments = Map::new();
            while let Some(r) = rest.strip_prefix("<arg_key>") {
                let Some((key, r)) = r.split_once("</arg_key>") else { break };
                let Some(r) = r.trim_start().strip_prefix("<arg_value>") else {
                    break;
                };
                let (value, r) = r.split_once("</arg_value>").unwrap_or((r, ""));
                arguments.insert(key.trim().to_string(), bare_argument(tools, name, key.trim(), value, false));
                rest = r.trim_start();
            }
            if !name.is_empty() {
                calls.push(ToolCall {
                    name: name.to_string(),
                    arguments,
                });
            }
        }
        calls
    }

    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        parse_calls_for(raw, &[])
    }

    /// Calls as the template renders them after a reply's text.
    pub fn calls(calls: &[ToolCall]) -> String {
        let mut s = String::new();
        for c in calls {
            s.push_str(MARKER);
            s.push_str(&c.name);
            for (k, v) in &c.arguments {
                let text = match v {
                    Value::String(t) => t.clone(),
                    other => qwen::py_json(other),
                };
                s.push_str(&format!("<arg_key>{k}</arg_key><arg_value>{text}</arg_value>"));
            }
            s.push_str(END);
        }
        s
    }

    pub fn response(r: &ToolResult) -> String {
        format!("<tool_response>{}</tool_response>", r.content)
    }
}

// ---- Nemotron 3.5 -------------------------------------------------------------------------------

/// Nemotron 3.5: XML declarations inside `<tools>` in the system turn; calls and results as
/// Qwen 3.5 writes them (`<tool_call><function=NAME><parameter=K>...`, `<tool_response>`).
pub mod nemotron {
    use super::*;

    /// A value as the template's `| string` writes it: text as is, the rest as Python prints it.
    fn py_str(v: &Value) -> String {
        match v {
            Value::String(s) => s.clone(),
            Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            Value::Null => "None".to_string(),
            other => qwen::py_json(other),
        }
    }

    /// An argument or an extra key: objects and arrays as JSON, the rest as `| string`.
    fn text(v: &Value) -> String {
        if v.is_object() || v.is_array() {
            qwen::py_json(v)
        } else {
            py_str(v)
        }
    }

    /// The template's `render_extra_keys`: every key of `o` not in `handled`, as an element.
    fn extra_keys(o: &Value, handled: &[&str], s: &mut String) {
        let Some(o) = o.as_object() else { return };
        for (k, v) in o.iter().filter(|(k, _)| !handled.contains(&k.as_str())) {
            s.push_str(&format!("\n<{k}>{}</{k}>", text(v)));
        }
    }

    /// The block the template adds to the system turn when tools are given.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tools {
            s.push_str(&format!("\n<function>\n<name>{}</name>", t.name));
            if !t.description.is_empty() {
                s.push_str(&format!("\n<description>{}</description>", t.description.trim()));
            }
            s.push_str("\n<parameters>");
            if let Some(props) = t.parameters.get("properties").and_then(Value::as_object) {
                for (name, f) in props {
                    s.push_str(&format!("\n<parameter>\n<name>{name}</name>"));
                    if let Some(ty) = f.get("type") {
                        s.push_str(&format!("\n<type>{}</type>", py_str(ty)));
                    }
                    if let Some(d) = f.get("description") {
                        s.push_str(&format!("\n<description>{}</description>", py_str(d).trim()));
                    }
                    if let Some(e) = f.get("enum") {
                        s.push_str(&format!("\n<enum>{}</enum>", qwen::py_json(e)));
                    }
                    extra_keys(f, &["name", "type", "description", "enum"], &mut s);
                    s.push_str("\n</parameter>");
                }
            }
            extra_keys(&t.parameters, &["type", "properties", "required"], &mut s);
            if let Some(r) = t.parameters.get("required") {
                s.push_str(&format!("\n<required>{}</required>", qwen::py_json(r)));
            }
            s.push_str("\n</parameters>\n</function>");
        }
        s.push_str("\n</tools>");
        s.push_str(
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
        );
        s
    }

    /// A call as the template renders it in a past reply, with its closing newline.
    pub fn call(c: &ToolCall) -> String {
        let mut s = format!("<tool_call>\n<function={}>\n", c.name);
        for (k, v) in &c.arguments {
            s.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", text(v)));
        }
        s.push_str("</function>\n</tool_call>\n");
        s
    }
}

// ---- Inkling-2 ----------------------------------------------------------------------------------

/// Inkling-2: tools are declared as one JSON array in a system message, a call is a model
/// message named after the function whose content is `{"name": ..., "args": {...}}`, and a
/// result is a tool message named after the function.
pub mod inkling {
    use super::*;

    /// The content kind that marks a call in a reply.
    pub const MARKER: &str = "<|content_invoke_tool_json|>";
    const END: &str = "<|end_message|>";

    /// `v` with the keys of every object sorted (the template's `tojson(sort_keys=true)`).
    fn sorted(v: &Value) -> Value {
        match v {
            Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
            Value::Object(o) => {
                let mut keys: Vec<&String> = o.keys().collect();
                keys.sort();
                Value::Object(keys.into_iter().map(|k| (k.clone(), sorted(&o[k]))).collect())
            }
            other => other.clone(),
        }
    }

    /// The system message that declares the tools.
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        let specs: Vec<Value> = tools
            .iter()
            .map(|t| {
                // (The template takes empty parameters as `{}`.)
                let empty = t.parameters.is_null() || t.parameters.as_object().is_some_and(|o| o.is_empty());
                let parameters = if empty { json!({}) } else { sorted(&t.parameters) };
                json!({ "description": t.description, "name": t.name, "parameters": parameters, "type": "function" })
            })
            .collect();
        format!("<|message_system|>tool_declare<|content_xml|>{}{END}", Value::Array(specs))
    }

    /// Every call of a reply decoded with its special tokens.
    pub fn parse_calls(raw: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        let mut parts = raw.split(MARKER);
        let mut before = parts.next().unwrap_or("");
        for part in parts {
            let body = part.split(END).next().unwrap_or(part);
            // The message is named after the function; the content names it again.
            let header = before.rsplit("<|message_model|>").next().unwrap_or("").trim();
            let v: Value = serde_json::from_str(body.trim()).unwrap_or(Value::Null);
            let name = v.get("name").and_then(Value::as_str).unwrap_or(header);
            if !name.is_empty() && !name.contains("<|") {
                calls.push(ToolCall {
                    name: name.to_string(),
                    arguments: v.get("args").and_then(Value::as_object).cloned().unwrap_or_default(),
                });
            }
            before = part;
        }
        calls
    }

    /// Calls as the template renders them after a reply's text.
    pub fn calls(calls: &[ToolCall]) -> String {
        let mut s = String::new();
        for c in calls {
            let mut keys: Vec<&String> = c.arguments.keys().collect();
            keys.sort();
            let args: Vec<String> = keys
                .into_iter()
                .map(|k| format!("{}:{}", Value::String(k.clone()), c.arguments[k]))
                .collect();
            s.push_str(&format!(
                "<|message_model|>{}{MARKER}{{\"name\":{},\"args\":{{{}}}}}{END}",
                c.name,
                Value::String(c.name.clone()),
                args.join(",")
            ));
        }
        s
    }

    /// A tool message with a call's result.
    pub fn response(r: &ToolResult) -> String {
        format!("<|message_tool|>{}<|content_text|>{}{END}", r.name, r.content)
    }
}

// ---- built-in tools (command line) --------------------------------------------------------------

/// Local wall-clock time: (`YYYY-MM-DD HH:MM:SS`, weekday, UTC offset in seconds, zone name).
pub fn local_now() -> (String, &'static str, i64, String) {
    local_at(crate::clock::unix_time().as_secs() as i64)
}

/// [`local_now`] at `secs` seconds since the Unix epoch.
pub fn local_at(secs: i64) -> (String, &'static str, i64, String) {
    let (offset, zone) = local_offset(secs);
    let t = secs + offset;
    let (days, rem) = (t.div_euclid(86400), t.rem_euclid(86400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    const DAYS: [&str; 7] = ["Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday"];
    let wd = DAYS[days.rem_euclid(7) as usize];
    (
        format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}", rem / 3600, rem % 3600 / 60, rem % 60),
        wd,
        offset,
        zone,
    )
}

#[cfg(unix)]
// `c_long` is i64 on 64-bit targets and i32 on 32-bit ones: the conversions are not no-ops everywhere.
#[allow(clippy::useless_conversion, clippy::unnecessary_cast)]
fn local_offset(secs: i64) -> (i64, String) {
    // struct tm as laid out by glibc, musl, bionic and Darwin (tm_gmtoff and tm_zone at the end).
    #[repr(C)]
    struct Tm {
        sec: i32,
        min: i32,
        hour: i32,
        mday: i32,
        mon: i32,
        year: i32,
        wday: i32,
        yday: i32,
        isdst: i32,
        gmtoff: std::ffi::c_long,
        zone: *const std::ffi::c_char,
    }
    unsafe extern "C" {
        // time_t is `long` on the Unix targets built here (glibc, musl, bionic, Darwin).
        fn localtime_r(t: *const std::ffi::c_long, out: *mut Tm) -> *mut Tm;
    }
    let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
    // SAFETY: localtime_r fills `tm` and returns it, or null on failure.
    let t = secs as std::ffi::c_long;
    let ok = unsafe { !localtime_r(&t, tm.as_mut_ptr()).is_null() };
    if !ok {
        return (0, "UTC".into());
    }
    let tm = unsafe { tm.assume_init() };
    let zone = if tm.zone.is_null() {
        String::new()
    } else {
        unsafe { std::ffi::CStr::from_ptr(tm.zone) }.to_string_lossy().into_owned()
    };
    (i64::from(tm.gmtoff), zone)
}

#[cfg(not(unix))]
fn local_offset(_secs: i64) -> (i64, String) {
    (0, "UTC".into())
}

/// "2026-10-24 14:05:09 Friday (UTC+09:00, JST)".
pub fn now_string() -> String {
    let (t, wd, off, zone) = local_now();
    format!("{t} {wd} ({})", zone_string(off, &zone))
}

/// "UTC+09:00, JST".
fn zone_string(off: i64, zone: &str) -> String {
    let sign = if off < 0 { '-' } else { '+' };
    let a = off.abs();
    let z = if zone.is_empty() { String::new() } else { format!(", {zone}") };
    format!("UTC{sign}{:02}:{:02}{z}", a / 3600, a % 3600 / 60)
}

/// The default system prompt of the command line, of [`crate::engine::SystemPrompt::Default`]
/// and of the C API: where the model runs and the local date, weekday and time zone. Not the
/// time of day, so that every conversation started on the same day has the same prompt (its
/// replies can be reproduced, and the cache of its prefix reused); a model that needs the time
/// asks the `get_current_datetime` tool ([`builtin_specs`]). The date is
/// [`crate::clock::prompt_time`]'s: today's, unless `OXINFER_PROMPT_TIME` pins it.
pub fn default_system_prompt(tools: bool) -> String {
    default_system_prompt_at(tools, crate::clock::prompt_time())
}

/// [`default_system_prompt`] at `secs` seconds since the Unix epoch.
pub fn default_system_prompt_at(tools: bool, secs: i64) -> String {
    let (t, wd, off, zone) = local_at(secs);
    let mut s = format!(
        "You are a helpful assistant running locally on the user's computer with oxinfer, an open-source inference engine. You have no internet access. The current local date is {} {wd} ({}).",
        &t[..10],
        zone_string(off, &zone)
    );
    if tools {
        s.push_str(" Use the provided tools when they help answer accurately; otherwise answer directly.");
    }
    s
}

pub fn builtin_specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "get_current_datetime".into(),
            description: "Returns the current local date, time, weekday and time zone.".into(),
            parameters: empty_object(),
        },
        ToolSpec {
            name: "calculate".into(),
            description: "Evaluates an arithmetic expression exactly. Supports + - * / % ^, parentheses, and sqrt, sin, cos, tan, ln, log10, exp, abs, floor, ceil, round, pi, e.".into(),
            parameters: json!({
                "type": "object",
                "properties": { "expression": { "type": "string", "description": "The expression, for example (3 + 4) * 2 ^ 10" } },
                "required": ["expression"]
            }),
        },
    ]
}

/// Runs a built-in tool; unknown tools and bad arguments come back as error text for the model.
pub fn run_builtin(call: &ToolCall) -> String {
    match call.name.as_str() {
        "get_current_datetime" => now_string(),
        "calculate" => match call.arguments.get("expression").and_then(|v| v.as_str()) {
            Some(e) => calc::evaluate(e).unwrap_or_else(|err| format!("error: {err}")),
            None => "error: missing argument \"expression\"".into(),
        },
        other => format!("error: unknown tool {other}"),
    }
}

// ---- Muse Glimmer --------------------------------------------------------------------------------

/// Muse Glimmer 1.5 (its `chat_template.jinja`): tools are declared in the system message as
/// JSON lines, a call is a message addressed to the tool (`<|start|>assistant to=NAME<|message|>`)
/// holding an `<atem:function_calls>` block, one call a message, and a result is a message of the
/// role `tool NAME` holding a `<tool_output>` block.
pub mod glimmer {
    use super::*;

    const START: &str = "<|start|>";
    const MESSAGE: &str = "<|message|>";
    /// The recipients whose messages are not calls.
    pub const OWN: [&str; 3] = ["self", "commentary", "user"];

    /// Text given to the template, with what could be read as structure broken (the template's
    /// `esc`): every special token is spelled `<|...|>`, and a bare media placeholder would be
    /// rewritten by the processor.
    pub fn esc(s: &str) -> String {
        s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
    }

    /// [`esc`] on one line (`esc_header`).
    pub fn esc_header(s: &str) -> String {
        esc(s).replace(['\r', '\n'], " ")
    }

    /// [`esc_header`] inside an attribute (`esc_attr`).
    pub fn esc_attr(s: &str) -> String {
        esc_header(s)
            .replace('&', "&amp;")
            .replace('"', "&quot;")
            .replace('\'', "&#39;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    }

    fn unesc_attr(s: &str) -> String {
        s.replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&#39;", "'")
            .replace("&quot;", "\"")
            .replace("&amp;", "&")
    }

    use super::deepseek::to_json;

    /// The part of the system message that declares the tools (`render_tool_defs`).
    pub fn tools_block(tools: &[ToolSpec]) -> String {
        let mut s = String::from(
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n// Tool metadata",
        );
        if !tools.is_empty() {
            s.push_str("\n{\"name\": \"\", \"description\": \"\"}");
        }
        s.push_str("\n// Function schemas");
        for t in tools {
            // Empty parameters are an empty object schema, and a schema that does not say
            // takes no other properties.
            let p = match t.parameters.as_object() {
                None if t.parameters.is_null() => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
                Some(o) if o.is_empty() => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
                Some(o) if !o.contains_key("additionalProperties") => {
                    let j = to_json(&t.parameters);
                    format!("{}, \"additionalProperties\": false}}", &j[..j.len() - 1])
                }
                _ => to_json(&t.parameters),
            };
            s.push_str(&format!(
                "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
                esc(&to_json(&Value::String(t.name.clone()))),
                esc(&to_json(&Value::String(t.description.clone()))),
                esc(&p)
            ));
        }
        s.push_str(
            "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\nto=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nto=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nTool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
        );
        s
    }

    /// The part of the system message that lists who a message can be addressed to
    /// (`render_valid_recipients`).
    pub fn recipients(tools: &[ToolSpec]) -> String {
        let mut s = String::from(
            "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
        );
        let mut names = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
        if let Some(first) = tools.first() {
            names.push(format!("\"{}\"", esc_header(&format!("[func_name] (e.g., {})", first.name))));
            s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
        names.push("\"user\"".to_string());
        s.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
        s.push_str(&format!("\n# Valid recipients: {}.", names.join(", ")));
        s
    }

    /// The content of a call's message (`render_atem`): strings as they are, the other values
    /// as JSON.
    pub fn call(c: &ToolCall) -> String {
        let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(&c.name));
        for (k, v) in &c.arguments {
            let value = match v {
                Value::String(t) => esc(t),
                other => esc(&to_json(other)),
            };
            s.push_str(&format!("<atem:parameter name=\"{}\">{value}</atem:parameter>\n", esc_attr(k)));
        }
        s.push_str("</atem:invoke>\n</atem:function_calls>");
        s
    }

    /// A tool's message with a call's result, up to its end token.
    pub fn response(r: &ToolResult) -> String {
        // (The template refuses a result without a name.)
        let name = if r.name.is_empty() { "tool" } else { r.name.as_str() };
        format!(
            "{START}tool {}{MESSAGE}<tool_output name=\"{}\">\n{}\n</tool_output>",
            esc_header(name),
            esc_attr(name),
            esc(&r.content)
        )
    }

    /// The value of the attribute `name` of a tag's inside (`<atem:invoke name="x">`: ` name="x"`).
    fn name_attr(tag: &str) -> Option<String> {
        let mut rest = tag;
        while let Some(i) = rest.find("name=\"") {
            // (A word of its own: not `rename="..."`.)
            let own = rest[..i].chars().next_back().is_none_or(|c| !c.is_alphanumeric() && c != '_');
            let value = &rest[i + 6..];
            let end = value.find('"')?;
            if own && end > 0 {
                return Some(unesc_attr(&value[..end]));
            }
            rest = &value[end..];
        }
        None
    }

    /// Every call of a reply decoded with its special tokens (what follows the generation
    /// prompt `<|start|>assistant`): the `<atem:invoke>` blocks of the messages that are not
    /// addressed to `self`, `commentary` or `user`. A parameter's value is JSON when it reads as
    /// JSON and text otherwise (not trimmed), as the release's response parser has it; one that
    /// `tools` declares a string stays the text the model wrote.
    pub fn parse_calls_for(raw: &str, tools: &[ToolSpec]) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for message in raw.split(START) {
            let Some((header, body)) = message.split_once(MESSAGE) else {
                continue;
            };
            let to = header
                .split_once("to=")
                .map_or("", |(_, r)| r.split_whitespace().next().unwrap_or(""));
            if to.is_empty() || OWN.contains(&to) {
                continue;
            }
            let body = ["<|eom|>", "<|eot|>", "<|end_of_text|>"]
                .iter()
                .fold(body, |b, end| b.split(end).next().unwrap_or(b));
            for inv in body.split("<atem:invoke").skip(1) {
                let Some((tag, rest)) = inv.split_once('>') else { continue };
                let name = name_attr(tag).unwrap_or_else(|| to.to_string());
                let rest = rest.split("</atem:invoke>").next().unwrap_or(rest);
                let mut arguments = Map::new();
                for par in rest.split("<atem:parameter").skip(1) {
                    let Some((tag, value)) = par.split_once('>') else { continue };
                    let Some(key) = name_attr(tag) else { continue };
                    let Some((value, _)) = value.split_once("</atem:parameter>") else {
                        continue;
                    };
                    let value = bare_argument(tools, &name, &key, value, true);
                    arguments.insert(key, value);
                }
                calls.push(ToolCall { name, arguments });
            }
        }
        calls
    }
}

/// A small arithmetic evaluator for the `calculate` tool. Integers are exact: an integer
/// literal and the sum, difference, product, remainder, whole power and exact quotient of
/// integers are computed in 128 bits (`evaluate`); anything else (a fraction, a function, an
/// inexact division, a result past 128 bits) is an `f64`.
pub mod calc {
    pub fn format(v: f64) -> String {
        if v.fract() == 0.0 && v.abs() < 1e15 {
            format!("{}", v as i64)
        } else {
            format!("{v}")
        }
    }

    /// The value of the expression as an `f64` (rounded when it is an integer past 2^53: see
    /// [`evaluate`] for the exact digits).
    pub fn eval(s: &str) -> Result<f64, String> {
        Ok(value(s)?.f())
    }

    /// The value of the expression as text: every digit of an integer result, else
    /// [`format()`] of the `f64`.
    pub fn evaluate(s: &str) -> Result<String, String> {
        Ok(match value(s)? {
            V::Int(i) => i.to_string(),
            V::F(f) => format(f),
        })
    }

    fn value(s: &str) -> Result<V, String> {
        let toks = lex(s)?;
        let mut p = P { t: &toks, i: 0 };
        let v = p.expr()?;
        if p.i != toks.len() {
            return Err(format!("unexpected {:?}", toks[p.i]));
        }
        if !v.f().is_finite() {
            return Err("result is not a finite number".into());
        }
        Ok(v)
    }

    /// A value: an exact integer, or a float.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum V {
        Int(i128),
        F(f64),
    }

    impl V {
        fn f(self) -> f64 {
            match self {
                V::Int(i) => i as f64,
                V::F(f) => f,
            }
        }

        /// `int(a, b)` when both are integers and it has a result, else `float` of the two.
        fn op(self, o: V, int: impl Fn(i128, i128) -> Option<i128>, float: impl Fn(f64, f64) -> f64) -> V {
            match (self, o) {
                (V::Int(a), V::Int(b)) => int(a, b).map_or_else(|| V::F(float(a as f64, b as f64)), V::Int),
                _ => V::F(float(self.f(), o.f())),
            }
        }
    }

    #[derive(Debug, Clone, PartialEq)]
    enum T {
        Num(V),
        Id(String),
        Op(char),
    }

    fn lex(s: &str) -> Result<Vec<T>, String> {
        let c: Vec<char> = s.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < c.len() {
            let ch = c[i];
            if ch.is_whitespace() {
                i += 1;
            } else if ch.is_ascii_digit() || ch == '.' {
                let st = i;
                while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.' || c[i] == '_') {
                    i += 1;
                }
                if i < c.len()
                    && (c[i] == 'e' || c[i] == 'E')
                    && i + 1 < c.len()
                    && (c[i + 1].is_ascii_digit() || c[i + 1] == '-' || c[i + 1] == '+')
                {
                    i += 2;
                    while i < c.len() && c[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let txt: String = c[st..i].iter().filter(|&&x| x != '_').collect();
                // Digits alone are an integer (one past 128 bits is a float).
                let v = match txt.parse::<i128>() {
                    Ok(n) if txt.bytes().all(|b| b.is_ascii_digit()) => V::Int(n),
                    _ => V::F(txt.parse().map_err(|_| format!("bad number {txt}"))?),
                };
                out.push(T::Num(v));
            } else if ch.is_alphabetic() {
                let st = i;
                while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                    i += 1;
                }
                out.push(T::Id(c[st..i].iter().collect::<String>().to_lowercase()));
            } else if "+-*/%^()×÷".contains(ch) {
                out.push(T::Op(match ch {
                    '×' => '*',
                    '÷' => '/',
                    o => o,
                }));
                i += 1;
            } else {
                return Err(format!("unexpected character {ch:?}"));
            }
        }
        Ok(out)
    }

    struct P<'a> {
        t: &'a [T],
        i: usize,
    }

    impl P<'_> {
        fn peek(&self) -> Option<&T> {
            self.t.get(self.i)
        }
        fn eat(&mut self, op: char) -> bool {
            if self.peek() == Some(&T::Op(op)) {
                self.i += 1;
                true
            } else {
                false
            }
        }
        fn expr(&mut self) -> Result<V, String> {
            let mut v = self.term()?;
            loop {
                if self.eat('+') {
                    v = v.op(self.term()?, i128::checked_add, |a, b| a + b);
                } else if self.eat('-') {
                    v = v.op(self.term()?, i128::checked_sub, |a, b| a - b);
                } else {
                    return Ok(v);
                }
            }
        }
        fn term(&mut self) -> Result<V, String> {
            let mut v = self.unary()?;
            loop {
                if self.eat('*') {
                    v = v.op(self.unary()?, i128::checked_mul, |a, b| a * b);
                } else if self.eat('/') {
                    // An integer when the division is exact.
                    let exact = |a: i128, b: i128| a.checked_rem(b).filter(|r| *r == 0).and_then(|_| a.checked_div(b));
                    v = v.op(self.unary()?, exact, |a, b| a / b);
                } else if self.eat('%') {
                    // (The sign of the dividend, as for floats.)
                    v = v.op(self.unary()?, i128::checked_rem, |a, b| a % b);
                } else {
                    return Ok(v);
                }
            }
        }
        fn unary(&mut self) -> Result<V, String> {
            if self.eat('-') {
                return Ok(match self.unary()? {
                    V::Int(i) => i.checked_neg().map_or(V::F(-(i as f64)), V::Int),
                    V::F(f) => V::F(-f),
                });
            }
            if self.eat('+') {
                return self.unary();
            }
            self.power()
        }
        fn power(&mut self) -> Result<V, String> {
            let base = self.atom()?;
            if self.eat('^') {
                // Right-associative, and binds tighter than a leading minus on its exponent.
                let e = self.unary()?;
                let whole = |a: i128, b: i128| a.checked_pow(u32::try_from(b).ok()?);
                return Ok(base.op(e, whole, f64::powf));
            }
            Ok(base)
        }
        fn atom(&mut self) -> Result<V, String> {
            match self.peek().cloned() {
                Some(T::Num(n)) => {
                    self.i += 1;
                    Ok(n)
                }
                Some(T::Op('(')) => {
                    self.i += 1;
                    let v = self.expr()?;
                    if !self.eat(')') {
                        return Err("missing )".into());
                    }
                    Ok(v)
                }
                Some(T::Id(id)) => {
                    self.i += 1;
                    match id.as_str() {
                        "pi" => return Ok(V::F(std::f64::consts::PI)),
                        "e" => return Ok(V::F(std::f64::consts::E)),
                        _ => {}
                    }
                    let arg = self.atom()?;
                    // (An integer rounds to itself.)
                    if let (V::Int(i), "abs" | "floor" | "ceil" | "round") = (arg, id.as_str()) {
                        return Ok(match id.as_str() {
                            "abs" => i.checked_abs().map_or(V::F((i as f64).abs()), V::Int),
                            _ => arg,
                        });
                    }
                    let arg = arg.f();
                    Ok(V::F(match id.as_str() {
                        "sqrt" => arg.sqrt(),
                        "sin" => arg.sin(),
                        "cos" => arg.cos(),
                        "tan" => arg.tan(),
                        "ln" => arg.ln(),
                        "log" | "log10" => arg.log10(),
                        "exp" => arg.exp(),
                        "abs" => arg.abs(),
                        "floor" => arg.floor(),
                        "ceil" => arg.ceil(),
                        "round" => arg.round(),
                        other => return Err(format!("unknown function {other}")),
                    }))
                }
                other => Err(format!("unexpected {other:?}")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Llama 3's calls: bare JSON (`parameters` or `arguments`, also as a JSON string), several
    /// apart by `;` or line breaks, after text on their line or before, after `<|python_tag|>`
    /// (built-in tools' `NAME.call(...)` too); a JSON object of an undeclared name is text, and
    /// a call's start inside text that goes on after it (`{"name": "x"}` in prose) is a call.
    #[test]
    fn llama_calls() {
        let args = |v: Value| v.as_object().unwrap().clone();
        let weather = ToolCall::new("get_weather", args(json!({"city": "Paris"})));
        let time = ToolCall::new("get_time", args(json!({"city": "Tokyo", "utc": true})));
        let tools = [
            ToolSpec::new("get_weather", "", json!({"type": "object"})),
            ToolSpec::new("get_time", "", json!({"type": "object"})),
        ];
        let w = r#"{"name": "get_weather", "parameters": {"city": "Paris"}}"#;
        let t = r#"{"name":"get_time","arguments":{"city":"Tokyo","utc":true}}"#;
        let cases: Vec<(String, Vec<ToolCall>)> = vec![
            (w.to_string(), vec![weather.clone()]),
            (format!("Let me check.\n\n{w}"), vec![weather.clone()]),
            (format!("Sure: {w}; {t}"), vec![weather.clone(), time.clone()]),
            (format!("{w}\n{t}\n"), vec![weather.clone(), time.clone()]),
            (format!("<|python_tag|>{w}"), vec![weather.clone()]),
            (format!("<|python_tag|>{w};<|python_tag|>{t}"), vec![weather.clone(), time.clone()]),
            (
                r#"{"name": "get_weather", "parameters": "{\"city\": \"Paris\"}"}"#.to_string(),
                vec![weather.clone()],
            ),
            (
                "{ \"name\" :\n \"get_weather\", \"parameters\": {\"city\": \"Paris\"}} and more".to_string(),
                vec![weather.clone()],
            ),
            (
                "<|python_tag|>brave_search.call(query=\"weather in \\\"Paris\\\"\", n=3)".to_string(),
                vec![ToolCall::new(
                    "brave_search",
                    args(json!({"query": "weather in \"Paris\"", "n": 3})),
                )],
            ),
            (r#"{"name": "Ada", "age": 3}"#.to_string(), vec![]),
            (format!(r#"{{"name": "Ada"}} then {w}"#), vec![weather.clone()]),
            (r#"Use {braces} and {"name": "get_weather""#.to_string(), vec![]),
            ("No call.".to_string(), vec![]),
        ];
        for (raw, want) in &cases {
            assert_eq!(&llama::parse_calls_for(raw, &tools), want, "{raw}");
        }
        // Without declared tools any name is a call.
        assert_eq!(
            llama::parse_calls(r#"{"name": "Ada", "age": 3}"#),
            vec![ToolCall::new("Ada", Map::new())]
        );
        // What the template writes for a past call parses back to it.
        for c in [&weather, &time] {
            assert_eq!(llama::parse_calls_for(&llama::call(c), &tools), vec![c.clone()]);
        }
        use llama::CallStart::*;
        let names = ["get_weather".to_string()];
        let at = |s: &str| llama::call_start(s, Some(&names));
        assert_eq!(at("a {"), Some(Maybe(2)));
        assert_eq!(at("a { \"na"), Some(Maybe(2)));
        assert_eq!(at("{\"name\": \"get_w"), Some(Maybe(0)));
        assert_eq!(at("{\"name\": \"get_x"), None);
        assert_eq!(at("{\"age\": 1} {\"name\": \"get_weather\""), Some(At(11)));
        assert_eq!(at("{}"), None);
        // A result is its content as a JSON string.
        assert_eq!(llama::response(&ToolResult::new("t", "a \"b\"\n")), r#""a \"b\"\n""#);
    }

    /// The default system prompt has the local date, weekday and zone, and no time of day: the
    /// same text a second later, another one the next day.
    #[test]
    fn default_system_prompt_is_the_same_all_day() {
        // Local noon of some day (a second later is the same day in every zone).
        let t = 1_800_000_000;
        let (now, _, _, _) = local_at(t);
        let part = |r: std::ops::Range<usize>| now[r].parse::<i64>().unwrap();
        let noon = t - (part(11..13) * 3600 + part(14..16) * 60 + part(17..19)) + 12 * 3600;
        let (now, weekday, _, _) = local_at(noon);
        assert_eq!(&now[11..], "12:00:00");
        for tools in [false, true] {
            let p = default_system_prompt_at(tools, noon);
            assert_eq!(p, default_system_prompt_at(tools, noon + 1));
            assert_eq!(p, default_system_prompt_at(tools, noon + 11 * 3600));
            assert_ne!(p, default_system_prompt_at(tools, noon + 86400));
            assert!(
                p.contains(&format!("The current local date is {} {weekday} (UTC", &now[..10])),
                "{p}"
            );
            assert!(!p.contains("12:00:00") && !p.contains(" time is "), "{p}");
            assert_eq!(p.contains("tools"), tools);
        }
        // The built-in tool still tells the time of day.
        let call = ToolCall {
            name: "get_current_datetime".into(),
            arguments: Default::default(),
        };
        let now = run_builtin(&call);
        assert_eq!(now.as_bytes()[13], b':', "{now}");
    }

    #[test]
    fn gemma_declaration_matches_the_template() {
        let t = ToolSpec {
            name: "get_weather".into(),
            description: "Weather for a city".into(),
            parameters: json!({"type":"object","properties":{"unit":{"type":"string","enum":["c","f"]},"city":{"type":"string","description":"City name"}},"required":["city"]}),
        };
        assert_eq!(
            gemma::declaration(&t),
            "<|tool>declaration:get_weather{description:<|\"|>Weather for a city<|\"|>,parameters:{properties:{city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>},unit:{enum:[<|\"|>c<|\"|>,<|\"|>f<|\"|>],type:<|\"|>STRING<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
        );
    }

    #[test]
    fn gemma_calls_parse() {
        let raw = "Let me check.<|tool_call>call:get_weather{city:<|\"|>Paris, FR<|\"|>,days:3,metric:true,tags:[<|\"|>a<|\"|>,2]}<tool_call|><|tool_response>";
        let c = gemma::parse_calls(raw);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].name, "get_weather");
        assert_eq!(c[0].arguments["city"], json!("Paris, FR"));
        assert_eq!(c[0].arguments["days"], json!(3));
        assert_eq!(c[0].arguments["metric"], json!(true));
        assert_eq!(c[0].arguments["tags"], json!(["a", 2]));
    }

    /// A call cut short inside a list (`max_tokens`), or a list closed by the wrong bracket,
    /// ends the parse: it used to loop forever, pushing empty strings.
    #[test]
    fn gemma_unclosed_lists_end() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let raws = [
                "<|tool_call>call:f{a:[",
                "<|tool_call>call:f{a:[1,<|\"|>x<|\"|>",
                "<|tool_call>call:f{a:[x",
                "<|tool_call>call:f{a:[}<tool_call|>",
                "<|tool_call>call:f{a:[1,,2],b:3}<tool_call|>",
            ];
            tx.send(raws.map(gemma::parse_calls)).ok();
        });
        let c = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("parse does not end");
        for calls in &c[..4] {
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name, "f");
            assert!(calls[0].arguments.is_empty());
        }
        assert_eq!(c[4][0].arguments["a"], json!([1, "", 2]));
        assert_eq!(c[4][0].arguments["b"], json!(3));
    }

    #[test]
    fn qwen3_json_calls_parse() {
        let raw = "<think>\n\n</think>\n\n<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"2 ^ 10\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_current_datetime\", \"arguments\": \"{}\"}\n</tool_call>";
        let c = qwen::parse_calls(raw);
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].name, "calculate");
        assert_eq!(c[0].arguments["expression"], json!("2 ^ 10"));
        assert_eq!(c[1].name, "get_current_datetime");
        assert!(c[1].arguments.is_empty());
    }

    #[test]
    fn qwen_calls_parse() {
        let raw = "<tool_call>\n<function=run_javascript>\n<parameter=code>\nconst x = 1;\nreturn x + 1;\n</parameter>\n<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>";
        let c = qwen::parse_calls(raw);
        assert_eq!(
            c,
            vec![ToolCall {
                name: "run_javascript".into(),
                arguments: json!({"code": "const x = 1;\nreturn x + 1;", "timeout": 5})
                    .as_object()
                    .unwrap()
                    .clone()
            }]
        );
    }

    #[test]
    fn qwen_string_parameters_stay_strings() {
        let raw =
            "<tool_call>\n<function=f>\n<parameter=zip>\n75001\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>";
        let tool = ToolSpec {
            name: "f".into(),
            description: String::new(),
            parameters: json!({"type": "object", "properties": {"zip": {"type": "string"}, "n": {"type": "integer"}}}),
        };
        let typed = qwen::parse_calls_for(raw, &[tool]);
        assert_eq!(typed[0].arguments["zip"], json!("75001"));
        assert_eq!(typed[0].arguments["n"], json!(3));
        assert_eq!(qwen::parse_calls(raw)[0].arguments["zip"], json!(75001));
    }

    #[test]
    fn bare_tool_arguments_follow_schema_references_and_literals() {
        let schema = json!({
            "$ref": "#/$defs/object",
            "$defs": {
                "code/~": {"maxLength": 5},
                "object": {"type":"object","properties": {
                    "zip": {"$ref": "#/$defs/code~1~0"},
                    "literal": {"const": "true"},
                    "choice": {"enum": ["null", "0"]},
                    "maybe": {"type": ["null", "string"]},
                    "empty": {"type": ["null", "string"]},
                    "ref": {"anyOf": [{"$ref": "#/$defs/code~1~0"}, {"type": "boolean"}]},
                    "flag": {"anyOf": [{"type":"boolean"},{"type":"string"}]},
                    "n": {"type":"integer"}
                }}
            }
        });
        let tools = [ToolSpec::new("f", "", schema)];
        let args = json!({"zip":"75001","literal":"true","choice":"null","maybe":"42","empty":null,"ref":"-1","flag":false,"n":2});
        let c = ToolCall::new("f", args.as_object().unwrap().clone());
        let calls = std::slice::from_ref(&c);
        assert_eq!(qwen::parse_calls_for(&qwen::call(&c, false), &tools), calls);
        assert_eq!(qwen::parse_calls_for(&qwen::call_qwen4(&c), &tools), calls);
        assert_eq!(minicpm::parse_calls_for(&minicpm::call(&c), &tools), calls);
        assert_eq!(glm::parse_calls_for(&glm::calls(calls), &tools), calls);
        let message = format!(" to=f<|message|>{}", glimmer::call(&c));
        assert_eq!(glimmer::parse_calls_for(&message, &tools), calls);
    }

    #[test]
    fn bare_arguments_keep_template_fallbacks() {
        // Malformed declarations, cycles or no declaration cannot
        // disambiguate a number from bare text.
        let tools = [ToolSpec::new(
            "f",
            "",
            json!({"properties": {
                "bad": {"$ref": "#/missing"},
                "loop": {"anyOf": [{"type":"string"}, {"$ref": "#/properties/loop"}]},
                "either": {"enum": [42,"42"]},
            }}),
        )];
        for key in ["bad", "loop", "either", "untyped"] {
            assert_eq!(bare_argument(&tools, "f", key, "42", false), json!(42));
        }
        let padded = "\u{00a0}42\u{00a0}";
        assert_eq!(bare_argument(&[], "f", "key", padded, false), json!(42));
        assert_eq!(bare_argument(&[], "f", "key", padded, true), json!(padded));
        assert_eq!(bare_argument(&[], "f", "key", r#""quoted""#, false), json!(r#""quoted""#));
        assert_eq!(bare_argument(&[], "f", "key", r#""quoted""#, true), json!("quoted"));
    }

    /// DeepSeek V4's DSML calls, as its encoder writes them (two calls, string and JSON values).
    #[test]
    fn deepseek_calls_parse() {
        let raw = "Let me compute.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"calculate\">\n<｜DSML｜parameter name=\"expression\" string=\"true\">2+2</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"search\">\n<｜DSML｜parameter name=\"q\" string=\"true\">a \"b\"</｜DSML｜parameter>\n<｜DSML｜parameter name=\"n\" string=\"false\">[1, 2]</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>";
        let c = deepseek::parse_calls(raw);
        let obj = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(
            c,
            vec![
                ToolCall {
                    name: "calculate".into(),
                    arguments: obj(json!({"expression": "2+2"}))
                },
                ToolCall {
                    name: "search".into(),
                    arguments: obj(json!({"q": "a \"b\"", "n": [1, 2]}))
                }
            ]
        );
    }

    #[test]
    fn calculator() {
        assert_eq!(calc::eval("(3 + 4) * 2 ^ 10").unwrap(), 7168.0);
        assert_eq!(calc::eval("-2^2").unwrap(), -4.0);
        assert_eq!(calc::eval("2^-1").unwrap(), 0.5);
        assert!((calc::eval("sqrt(2) * sqrt 2").unwrap() - 2.0).abs() < 1e-12);
        assert_eq!(calc::format(calc::eval("10 % 4 + 1_000").unwrap()), "1002");
        assert!(calc::eval("1 +").is_err());
    }

    /// Integer arithmetic is exact past the 53 bits of an `f64`; what is no integer is a float.
    #[test]
    fn calculator_integers_are_exact() {
        let run = |e: &str| run_builtin(&ToolCall::new("calculate", json!({ "expression": e }).as_object().unwrap().clone()));
        assert_eq!(run("987654321 * 123456789"), "121932631112635269");
        assert_eq!(run("987654321 × 123456789 - 1"), "121932631112635268");
        assert_eq!(run("-(2^100) + 1"), "-1267650600228229401496703205375");
        assert_eq!(run("2^64 * 2^62"), "85070591730234615865843651857942052864");
        assert_eq!(run("121932631112635269 / 123456789"), "987654321");
        assert_eq!(run("(10^30 + 7) % 10^9"), "7");
        assert_eq!(run("-7 % 3"), "-1");
        assert_eq!(run("abs(-9007199254740993) + round 2 - floor(1) + ceil 0"), "9007199254740994");
        assert_eq!(run("12345678901234567890123 - 12345678901234567890000"), "123");
        // Inexact division, fractions, functions and exponents that are no whole number: floats.
        assert_eq!(run("7 / 2"), "3.5");
        assert_eq!(run("1 / 3"), (1.0f64 / 3.0).to_string());
        assert_eq!(run("2 ^ -1"), "0.5");
        assert_eq!(run("2 ^ 0.5 * 2 ^ 0.5"), calc::format(2f64.powf(0.5) * 2f64.powf(0.5)));
        assert_eq!(run("1.5 * 2"), "3");
        assert_eq!(run("1e3 + 1"), "1001");
        assert_eq!(run("sqrt 16"), "4");
        // Past 128 bits: a float, as before.
        assert_eq!(run("2^127"), calc::format(2f64.powi(127)));
        assert_eq!(run("2^126 * 4 / 4"), calc::format(2f64.powi(126)));
        assert_eq!(run("340282366920938463463374607431768211456 + 0"), calc::format(2f64.powi(128)));
        assert_eq!(run("1 / 0"), "error: result is not a finite number");
        assert_eq!(run("5 % 0"), "error: result is not a finite number");
        assert_eq!(run("2 ^ 5000"), "error: result is not a finite number");
        assert_eq!(calc::eval("987654321 * 123456789").unwrap(), 121932631112635269i64 as f64);
    }
}
