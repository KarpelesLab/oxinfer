//! [`Engine::chat`]: a whole conversation (system, user, assistant and tool messages) rendered in
//! the model's chat format and run, as stateless chat APIs (OpenAI's chat completions) send it.
//! When the conversation extends the one of the previous call, its tokens are already in the
//! cache and only the new ones are fed.

use super::*;

/// Who wrote a [`Message`].
///
/// A new role goes at the end: the value of a variant (`as u8`) does not change between releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Role {
    /// Instructions; all system messages are joined into the system prompt (DeepSeek V4.1
    /// writes one that stands among the other messages where it stands).
    System,
    #[default]
    User,
    /// A past reply of the model (its text and tool calls).
    Assistant,
    /// The result of a tool call of the assistant message before it.
    Tool,
    /// A `latest_reminder` message of DeepSeek V4 / V4.1 (the date, the place, the language:
    /// [`chat::Turn::Reminder`]), written where it stands. An error for the other chat formats.
    LatestReminder,
}

/// One message of a conversation for [`Engine::chat`].
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// User messages: attachments placed before the text (see [`Engine::send_with_media`]; for
    /// another order, `parts`).
    pub media: Attachments,
    /// Assistant messages: the calls the reply ended on.
    pub tool_calls: Vec<ToolCall>,
    /// Tool messages: the name of the tool whose result this is.
    pub name: Option<String>,
    /// Assistant messages: the reply's reasoning, when the client sends it back (OpenAI's
    /// `reasoning_content`, Anthropic's thinking blocks). Written by the chat formats that keep
    /// the reasoning of some past replies (DeepSeek V4 / V4.1: of the replies after the last
    /// user message, and of all of them when tools are declared); the others leave it out.
    pub reasoning: Option<String>,
    /// Tool messages: which call of the assistant message before it this answers (0 for the
    /// first), when known. DeepSeek V4 / V4.1 write a round's results in the order of the
    /// calls, as their encoders do.
    pub call: Option<usize>,
    /// User messages: the content as the blocks it was given in, when their order is known
    /// ([`Message::user_parts`]; empty otherwise). A format whose template keeps a message's
    /// blocks in order (DeepSeek V4.1: text, image, text) renders these; every other format
    /// renders `media`, then `content`. Also for a tool message whose result has images
    /// (DeepSeek V4.1: `media` holds them; the other formats refuse attachments there).
    pub parts: Vec<Part>,
    /// User and assistant messages: the task the message is given for (DeepSeek V4 / V4.1:
    /// [`chat::Turn::Task`]; an error for the other chat formats). As the last message's, the
    /// model answers the task instead of replying.
    pub task: Option<chat::Task>,
}

/// One block of a user message's content ([`Message::parts`]).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Part {
    Text(String),
    /// The next image of the message's attachments ([`Attachments::images`], then its decoded
    /// pictures).
    Image,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            ..Self::default()
        }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }
    /// The result of the call of tool `name`.
    pub fn tool(name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            ..Self::new(Role::Tool, content)
        }
    }
    /// A `latest_reminder` message ([`Role::LatestReminder`]).
    pub fn latest_reminder(content: impl Into<String>) -> Self {
        Self::new(Role::LatestReminder, content)
    }
    pub fn with_media(mut self, media: Attachments) -> Self {
        self.media = media;
        self
    }
    /// The message with a task ([`Message::task`]).
    pub fn with_task(mut self, task: chat::Task) -> Self {
        self.task = Some(task);
        self
    }
    /// The message with its content as blocks in order ([`Message::parts`]): a user message's,
    /// or a tool result's.
    pub fn with_parts(mut self, parts: Vec<Part>) -> Self {
        self.parts = parts;
        self
    }
    /// A user message of blocks in order, `media` holding the images of its [`Part::Image`]
    /// blocks. `content` is the text blocks joined by a newline, which with `media` is what a
    /// format that does not keep the order renders.
    pub fn user_parts(parts: Vec<Part>, media: Attachments) -> Self {
        let texts: Vec<&str> = parts
            .iter()
            .filter_map(|p| match p {
                Part::Text(t) => Some(t.as_str()),
                Part::Image => None,
            })
            .collect();
        Self {
            content: texts.join("\n"),
            media,
            parts,
            ..Self::new(Role::User, "")
        }
    }
    pub fn with_tool_calls(mut self, calls: Vec<ToolCall>) -> Self {
        self.tool_calls = calls;
        self
    }
    /// An assistant message with its reasoning ([`Message::reasoning`]).
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }

    /// Parses `{"role": "system" | "user" | "assistant" | "tool" | "latest_reminder", "content": "...", "media": {...}
    /// (the [`Attachments::from_json`] format), "tool_calls": [{"name": ..., "arguments": {...}}],
    /// "name": "..." (a tool message's tool), "reasoning_content": "..." (a past reply's
    /// reasoning), "call": N (a tool message's call, from 0), "parts": ["text", {"type":
    /// "image"}, ...] (a user message's blocks in order, see [`Message::parts`]: strings or
    /// `{"type": "text", "text": ...}`, and one `{"type": "image"}` per image of `media`;
    /// `content` defaults to the text blocks joined by a newline; also a tool message's, for a
    /// result with images), "task": "query" (a user or assistant message's task, see
    /// [`chat::Task`])}` (every key but `role` optional; the C API's format).
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let o = v.as_object().context("message: expected a JSON object")?;
        let role = match o.get("role").and_then(|r| r.as_str()) {
            Some("system") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            Some("latest_reminder") => Role::LatestReminder,
            r => bail!("message: unknown role {r:?} (system, user, assistant, tool, latest_reminder)"),
        };
        let mut m = Message::new(role, o.get("content").and_then(|c| c.as_str()).unwrap_or_default());
        for (k, val) in o {
            match k.as_str() {
                "role" | "content" => {}
                "media" => m.media = Attachments::from_json(val)?,
                "tool_calls" => m.tool_calls = serde_json::from_value(val.clone()).context("message: tool_calls")?,
                "name" => m.name = val.as_str().map(str::to_string),
                "reasoning_content" => m.reasoning = val.as_str().map(str::to_string),
                "call" => m.call = val.as_u64().map(|n| n as usize),
                "task" => {
                    let name = val.as_str().context("message: task: expected a name")?;
                    m.task = Some(name.parse().map_err(|e: String| anyhow!("message: {e}"))?);
                }
                "parts" => {
                    for p in val.as_array().context("message: parts: expected an array")? {
                        m.parts.push(match (p.as_str(), p.get("type").and_then(|t| t.as_str())) {
                            (Some(t), _) => Part::Text(t.to_string()),
                            (_, Some("text")) => Part::Text(p["text"].as_str().context("message: a text part without text")?.to_string()),
                            (_, Some("image")) => Part::Image,
                            _ => bail!("message: parts are strings, {{\"type\": \"text\", \"text\": ...}} or {{\"type\": \"image\"}}"),
                        });
                    }
                }
                _ => bail!("message: unknown key {k:?}"),
            }
        }
        if !m.parts.is_empty() {
            if !matches!(role, Role::User | Role::Tool) {
                bail!("message: parts go in user and tool messages");
            }
            if !o.contains_key("content") {
                m.content = Message::user_parts(m.parts.clone(), Attachments::default()).content;
            }
        }
        if m.task.is_some() && !matches!(role, Role::User | Role::Assistant) {
            bail!("message: a task goes on a user or assistant message");
        }
        Ok(m)
    }
}

/// The messages of the conversation the cache holds ([`Engine::send`] for a chat format that
/// renders whole conversations), and the soft tokens of their attachments.
#[derive(Default)]
pub(crate) struct SessionMessages {
    messages: Vec<Message>,
    /// For each message with attachments, in order: their placeholders and soft tokens.
    media: Vec<(String, Vec<mm::MmFeature>)>,
}

impl SessionMessages {
    /// Whether the last message is a reply that ended on tool calls (results can follow).
    pub(crate) fn answers_calls(&self) -> bool {
        self.messages
            .last()
            .is_some_and(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())
    }
}

impl ChatConfig {
    /// A conversation of `turns` under these settings, for
    /// [`ChatFormat::conversation_prompt`].
    pub(crate) fn conversation<'a>(&'a self, system: Option<&'a str>, turns: &'a [chat::Turn<'a>]) -> chat::Conversation<'a> {
        /// What `{"type": "json_object"}` asks for, as a schema.
        static OBJECT: std::sync::LazyLock<serde_json::Value> = std::sync::LazyLock::new(|| serde_json::json!({"type": "object"}));
        let mut conv = chat::Conversation::new(turns);
        (conv.system, conv.tools, conv.think, conv.effort) = (system, &self.tools, self.think, self.reasoning_effort);
        conv.keep_reasoning = self.keep_reasoning;
        conv.drop_reasoning = self.drop_reasoning;
        conv.response_format = match &self.response_format {
            ResponseFormat::JsonSchema(schema) => Some(schema),
            ResponseFormat::JsonObject => Some(&OBJECT),
            _ => None,
        };
        conv.json_object = matches!(self.response_format, ResponseFormat::JsonObject);
        conv
    }
}

/// The dates of the conversations an engine and its forks rendered ([`Engine::chat`],
/// [`Engine::send`] for a format that renders whole conversations): the time each started
/// at, which dates its prompt at every later turn ([`crate::clock::prompt_dated`]: the
/// default system prompt's date, and the one a chat template writes itself).
///
/// Conversations have no identity beyond their messages: one is known by how it starts. A
/// key names the messages up to some point of a conversation ([`ConversationDates::keys`]);
/// kept are the first turn of each (the messages before the first reply), its latest
/// request and that request with its reply. A request past its first turn has the date of
/// the longest of its starts that is kept; a request at its first turn is a new
/// conversation, dated now.
///
/// With a prompt cache, the dates are also written in its directory
/// ([`ConversationDates::FILE`]) and read from there by the next engine: a conversation
/// restored from the cache after a restart is rendered with the date its snapshot was.
#[derive(Default)]
pub(crate) struct ConversationDates {
    /// A key to its time (seconds since the Unix epoch) and when it was last used.
    kept: std::collections::HashMap<u64, (i64, u64)>,
    /// Use number and key, oldest first. Eviction and removal of earlier
    /// requests update this alongside `kept` under the same session lock.
    order: std::collections::BTreeSet<(u64, u64)>,
    /// Counts the uses.
    used: u64,
    /// Where the dates are written as they come (`KEY SECONDS` lines, the latest of a key
    /// counts).
    file: Option<std::path::PathBuf>,
    /// The lines of the file, about: it is written again once it holds several times what
    /// is kept.
    lines: usize,
}

impl ConversationDates {
    /// Keys kept (by an engine and its forks together; about three for a conversation).
    const KEPT: usize = 8192;
    /// The file of a prompt cache's directory.
    pub(crate) const FILE: &'static str = "conversation-dates";

    fn system_key(system: &SystemPrompt) -> u64 {
        use crate::snapshot::{hash_fast, hash_pair};
        match system {
            SystemPrompt::Default => hash_fast(b"default\0"),
            SystemPrompt::None => hash_fast(b"none\0"),
            SystemPrompt::Text(t) => hash_pair(b"text\0", t.as_bytes()),
        }
    }

    /// Extend the key exactly as in existing conversation-dates files, without
    /// making a copy of the message. The header holds 16 hex digits, two NULs
    /// and up to three decimal digits for the role.
    fn next_key(previous: u64, role: Role, text: &str) -> u64 {
        use std::io::Write;
        let mut header = [0u8; 21];
        let mut out = &mut header[..];
        write!(out, "{previous:016x}\0{}\0", role as u8).unwrap();
        let len = 21 - out.len();
        crate::snapshot::hash_pair(&header[..len], text.as_bytes())
    }

    /// The key of each start of `messages` (`keys[i]`: of `messages[..=i]`) under the
    /// configured system prompt `system`: a hash of the roles and the texts, the same in
    /// every process.
    fn keys(system: &SystemPrompt, messages: &[Message]) -> Vec<u64> {
        let mut h = Self::system_key(system);
        messages
            .iter()
            .map(|m| {
                h = Self::next_key(h, m.role, &m.content);
                h
            })
            .collect()
    }

    /// How many messages open the conversation of `messages` (those before the first reply),
    /// and whether it is past them.
    fn opening(messages: &[Message]) -> (usize, bool) {
        let n = messages
            .iter()
            .position(|m| matches!(m.role, Role::Assistant | Role::Tool))
            .unwrap_or(messages.len());
        (n, n < messages.len())
    }

    /// The date kept for the longest start among `keys`.
    fn find(&self, keys: &[u64]) -> Option<i64> {
        keys.iter().rev().find_map(|k| self.kept.get(k)).map(|d| d.0)
    }

    /// Looks up a continuation without recording a turn or changing the eviction order.
    /// Hash the messages before taking the lock shared by all sessions.
    pub(super) fn lookup(dates: &std::sync::Mutex<Self>, system: &SystemPrompt, messages: &[Message]) -> Option<i64> {
        if !Self::opening(messages).1 {
            return None;
        }
        let keys = Self::keys(system, messages);
        dates.lock().unwrap_or_else(|e| e.into_inner()).find(&keys)
    }

    fn remove(&mut self, key: u64) {
        if let Some((_, used)) = self.kept.remove(&key) {
            self.order.remove(&(used, key));
        }
    }

    fn touch(&mut self, key: u64) {
        if let Some(d) = self.kept.get_mut(&key) {
            self.order.remove(&(d.1, key));
            self.used += 1;
            d.1 = self.used;
            self.order.insert((self.used, key));
        }
    }

    /// Keeps `secs` for `key`, the least recently used key making room.
    fn keep(&mut self, key: u64, secs: i64) {
        self.used += 1;
        let previous = self.kept.insert(key, (secs, self.used));
        if let Some((_, used)) = previous {
            self.order.remove(&(used, key));
        }
        self.order.insert((self.used, key));
        if self.kept.len() > Self::KEPT
            && let Some((_, oldest)) = self.order.pop_first()
        {
            self.kept.remove(&oldest);
        }
        let known = previous.is_some_and(|old| old.0 == secs);
        if known {
            return;
        }
        let Some(file) = &self.file else { return };
        use std::io::Write;
        // (One short line, appended whole: other engines of the directory write theirs.)
        let line = format!("{key:016x} {secs}\n");
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(file)
            .and_then(|mut f| f.write_all(line.as_bytes()));
        self.lines += 1;
        if self.lines > 4 * Self::KEPT {
            self.rewrite();
        }
    }

    /// Reads the dates written in the prompt cache `dir`, and writes there those that come.
    pub(crate) fn open(&mut self, dir: &std::path::Path) {
        let file = dir.join(Self::FILE);
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        for line in text.lines() {
            self.lines += 1;
            let Some((key, secs)) = line.split_once(' ') else { continue };
            let (Ok(key), Ok(secs)) = (u64::from_str_radix(key, 16), secs.parse::<i64>()) else {
                continue;
            };
            self.keep(key, secs);
        }
        self.file = Some(file);
        if self.lines > 2 * Self::KEPT {
            self.rewrite();
        }
    }

    /// Writes the file again with what is kept, oldest first: it grew to several times that.
    fn rewrite(&mut self) {
        let Some(file) = &self.file else { return };
        use std::fmt::Write;
        let mut text = String::new();
        for &(_, key) in &self.order {
            writeln!(text, "{key:016x} {}", self.kept[&key].0).unwrap();
        }
        let written = crate::snapshot::write_atomic(file, |w| {
            use std::io::Write;
            Ok(w.write_all(text.as_bytes())?)
        });
        if written.is_ok() {
            self.lines = self.order.len();
        }
    }
}

impl Engine {
    /// Explicit saves may resume a turn with only the next user message
    /// or tool result. Whole-conversation templates need the original
    /// messages, including typed calls and reasoning, to render that turn.
    /// Never include attachment data, filenames or soft tokens here.
    pub(super) fn snapshot_conversation(&self) -> Option<serde_json::Value> {
        use serde_json::json;
        let msgs = &self.session.messages;
        if self.chat_ids.is_none() || msgs.is_empty() || !self.session.media.is_empty() || !self.session_media().is_empty() {
            return None;
        }
        let mut saved = Vec::with_capacity(msgs.len());
        for m in msgs {
            if !m.media.is_empty() {
                return None;
            }
            let role = match m.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
                Role::LatestReminder => "latest_reminder",
            };
            let mut v = json!({"role":role, "content":m.content});
            if let Some(name) = &m.name {
                v["name"] = json!(name);
            }
            if let Some(call) = m.call {
                v["call"] = json!(call);
            }
            if let Some(task) = m.task {
                v["task"] = json!(task.name());
            }
            if let Some(reasoning) = &m.reasoning {
                v["reasoning_content"] = json!(reasoning);
            }
            if !m.tool_calls.is_empty() {
                v["tool_calls"] = json!(m.tool_calls);
            }
            if !m.parts.is_empty() {
                let mut texts = Vec::with_capacity(m.parts.len());
                for part in &m.parts {
                    let Part::Text(text) = part else { return None };
                    texts.push(text);
                }
                v["parts"] = json!(texts);
            }
            saved.push(v);
        }
        let secs = ConversationDates::lookup(&self.dates, &self.config.system, msgs);
        let mut value = json!({"time":secs});
        value["messages"] = serde_json::Value::Array(saved);
        Some(value)
    }

    /// Called only after a complete, checked, explicit restore. A cache
    /// prefix belongs to the incoming request, never to the saved chat.
    pub(super) fn restore_conversation(&mut self, value: &serde_json::Value) -> Result<()> {
        let list = value["messages"].as_array().context("snapshot: expected conversation messages")?;
        let mut messages = Vec::new();
        for v in list {
            if v.get("media").is_some() || v["content"].as_str().is_none() {
                bail!("snapshot: expected text messages");
            }
            let m = Message::from_json(v)?;
            if m.parts.contains(&Part::Image) {
                bail!("snapshot: unexpected image in text conversation");
            }
            messages.push(m);
        }
        if !messages.last().is_some_and(|m| m.role == Role::Assistant) {
            bail!("snapshot: conversation must end with a reply");
        }
        if let Some(secs) = value["time"].as_i64()
            && let Some(&key) = ConversationDates::keys(&self.config.system, &messages).last()
        {
            self.dates.lock().unwrap_or_else(|e| e.into_inner()).keep(key, secs);
        }
        self.session = SessionMessages {
            messages,
            media: Vec::new(),
        };
        Ok(())
    }

    /// Runs a whole conversation and generates the next reply, streaming it to `on_delta`. The
    /// conversation replaces the engine's: system messages (joined) are the system prompt
    /// ([`ChatConfig::system`] when there are none), consecutive user messages form one turn,
    /// assistant messages are past replies (their thinking is not part of the conversation) and
    /// tool messages the results of the calls before them. DeepSeek V4 / V4.1 conversations are
    /// rendered as their encoders render them ([`ChatFormat::conversation_prompt`]): a past
    /// reply's [`Message::reasoning`] is written where the encoder keeps it, and V4.1 leaves a
    /// system message among the others where it stands. The last message is usually a user
    /// or tool message; after an assistant message the model continues that reply. [`ChatConfig`]
    /// gives thinking, the tools and the reply length.
    ///
    /// When the conversation's tokens start with those the cache holds from the previous call
    /// (the same conversation with the reply and new messages appended, the reply rendered as the
    /// model wrote it), only the new tokens are fed ([`Stats::cached_tokens`]); models without
    /// recurrent state (Gemma, Qwen3, Llama) also keep the part the conversations share when
    /// they differ later, and Inkling-2, DeepSeek V4 / V4.1 and Qwen3.5 / 3.6 / 3.8 the part up
    /// to their latest checkpoint within it
    /// ([`EngineOptions::prompt_checkpoints`]: the shared system prefix and each prompt but its
    /// last token, so a next turn whose past reply lost its thinking reuses the whole previous
    /// prompt). Otherwise the conversation starts over, or, with a prompt cache
    /// ([`EngineOptions::prompt_cache`]), from the stored snapshot that saves the most.
    /// Attachments in the reused part must be the ones the cache holds there (their soft tokens'
    /// embeddings are compared, see [`crate::snapshot::MediaMarks`]); Qwen models, whose images
    /// take position tables of their own, start over when the reused part has any.
    /// With [`Engine::set_interventions`] active, the full prompt runs on every call.
    pub fn chat(&mut self, messages: &[Message], on_delta: &mut dyn FnMut(&Delta) -> Flow) -> Result<Reply> {
        let (secs, request, _date) = self.date_conversation(messages);
        // (The attachments' placeholder texts of this rendering, for the earlier turns'.)
        *self.media_texts.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        let (prompt, feats) = self.render_prompt(messages)?;
        let reply = self.cached_prompt(&prompt, &feats, Some(messages), on_delta);
        *self.media_texts.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        let reply = reply?;
        self.date_reply(request, &reply, secs);
        // (What [`Engine::send`] continues, for a format that renders whole conversations.)
        if self.whole_conversations() {
            let mut held = messages.to_vec();
            held.push(self.reply_message(&reply));
            self.session = SessionMessages {
                messages: held,
                media: Vec::new(),
            };
        }
        Ok(reply)
    }

    /// Whether [`Engine::send`] renders the session's messages again: the chat format renders
    /// whole conversations, and the context is the one of those messages (an empty one
    /// included).
    pub(super) fn session_known(&self) -> bool {
        self.whole_conversations() && (!self.session.messages.is_empty() || (self.context_len() == 0 && self.unfed.is_none()))
    }

    /// For the calls that feed one turn with the format's own methods: an error when the
    /// settings ask for what only a format that renders whole conversations writes.
    pub(super) fn check_format_options(&self) -> Result<()> {
        if !self.whole_conversations() {
            if self.config.latest_reminder.is_some() {
                bail!("this model's chat format has no latest_reminder message");
            }
            if self.config.task.is_some() {
                bail!("this model's chat format has no task tokens");
            }
        }
        Ok(())
    }

    /// `reply` as the message a conversation holds it as: its text, its calls, and its
    /// reasoning when it was generated in thinking mode (not the answer to a task, nor the
    /// continuation of a reply).
    fn reply_message(&self, reply: &Reply) -> Message {
        let mut m = Message::assistant(reply.text.clone()).with_tool_calls(reply.tool_calls.clone());
        if self.thought {
            m.reasoning = Some(reply.thinking.clone());
        }
        m
    }

    /// [`Engine::send`] and [`Engine::send_tool_results`] for a format that renders whole
    /// conversations: `new` joins the session's messages, the conversation is rendered as
    /// [`Engine::chat`] renders it, and the reply joins them.
    pub(super) fn send_session(&mut self, new: Vec<Message>, on_delta: &mut dyn FnMut(&Delta) -> Flow) -> Result<Reply> {
        // (The cache may start over on the way, which forgets the engine's session.)
        let mut s = std::mem::take(&mut self.session);
        let (held, held_media) = (s.messages.len(), s.media.len());
        s.messages.extend(new);
        let reply = self.run_session(&mut s, on_delta);
        match &reply {
            Ok(r) => {
                s.messages.push(self.reply_message(r));
            }
            Err(_) => {
                s.messages.truncate(held);
                s.media.truncate(held_media);
            }
        }
        // (A failed first message leaves an empty context, or one that is not this session's.)
        if !s.messages.is_empty() || self.context_len() == 0 {
            self.session = s;
        }
        reply
    }

    fn run_session(&mut self, s: &mut SessionMessages, on_delta: &mut dyn FnMut(&Delta) -> Flow) -> Result<Reply> {
        let (secs, request, _date) = self.date_conversation(&s.messages);
        *self.media_texts.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        let (messages, held) = (&s.messages, &mut s.media);
        let (mut feats, mut k) = (Vec::new(), 0);
        let prompt = render_conversation(self.fmt, &self.config, messages, &|| self.default_system(messages), &mut |media| {
            if media.is_empty() {
                return Ok(String::new());
            }
            // (An attachment is encoded once: with the message that brought it.)
            if k == held.len() {
                held.push(self.prepare_media(media)?);
            }
            let (text, f) = &held[k];
            k += 1;
            feats.extend(f.iter().cloned());
            self.note_media_text(media, text);
            Ok(text.clone())
        })?;
        let ids = self.session_ids(&prompt)?;
        let reply = self.cached_prompt_ids(ids, &feats, Some(messages), on_delta);
        *self.media_texts.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        if let Ok(r) = &reply {
            self.date_reply(request, r, secs);
        }
        reply
    }

    /// The conversation [`Engine::send`] would render for the message `user` (no attachments)
    /// after the session's messages; None when it appends a turn instead (another chat format,
    /// a context whose messages the engine does not hold).
    pub(super) fn session_prompt(&self, user: &str) -> Option<Result<chat::Prompt>> {
        if !self.session_known() {
            return None;
        }
        let mut messages = self.session.messages.clone();
        messages.push(Message::user(user));
        let _date = self.dated(&messages);
        // (The placeholders of the attachments the session's messages brought.)
        let mut held = self.session.media.iter();
        Some(render_conversation(
            self.fmt,
            &self.config,
            &messages,
            &|| self.default_system(&messages),
            &mut |media| {
                Ok(if media.is_empty() {
                    String::new()
                } else {
                    held.next().map(|m| m.0.clone()).unwrap_or_default()
                })
            },
        ))
    }

    /// The tokens of the session's conversation `prompt`: when its text is the text the cache
    /// holds and more, the cache's own tokens (the replies as the model wrote them, which
    /// their text tokenized again need not be) and those of what follows; else the prompt's.
    pub(super) fn session_ids(&self, prompt: &chat::Prompt) -> Result<Vec<u32>> {
        if let Some(ctx) = self.chat_ids.as_ref().filter(|c| c.len() == self.context_len()) {
            let mut held = ctx.clone();
            held.extend(self.unfed);
            let rest = self.tok.decode(&held, false).ok().and_then(|text| prompt.after(&text));
            if let Some(rest) = rest {
                held.extend(rest.encode(&self.tok)?);
                return Ok(held);
            }
        }
        prompt.encode(&self.tok)
    }

    /// The tokens of the prompt [`Engine::chat`] would feed for `messages` (the whole
    /// conversation as the model's chat format renders it, attachments' soft tokens included).
    pub fn chat_prompt_ids(&self, messages: &[Message]) -> Result<Vec<u32>> {
        self.render_prompt(messages)?.0.encode(&self.tok)
    }

    /// Generates a raw continuation as [`Engine::complete`] in a fresh context. The prompt
    /// replaces the current conversation, reusing matching prefixes and snapshots as
    /// [`Engine::chat`] does. Use [`Engine::complete`] to append to the existing context.
    pub fn complete_cached(&mut self, prompt: &str, on_delta: &mut dyn FnMut(&Delta) -> Flow) -> Result<Reply> {
        let prompt = chat::Prompt::template(self.completion_text(prompt, true));
        self.cached_prompt(&prompt, &[], None, on_delta)
    }

    /// Like [`Engine::complete_cached`] for exact token IDs. Include any desired start
    /// token in `ids`, as with [`Engine::complete_ids`].
    pub fn complete_ids_cached(&mut self, ids: &[u32], on_delta: &mut dyn FnMut(&Delta) -> Flow) -> Result<Reply> {
        self.tok.validate_ids(ids, self.info.vocab_size)?;
        self.cached_prompt_ids(ids.to_vec(), &[], None, on_delta)
    }

    fn cached_prompt(
        &mut self,
        prompt: &chat::Prompt,
        feats: &[mm::MmFeature],
        messages: Option<&[Message]>,
        on_delta: &mut dyn FnMut(&Delta) -> Flow,
    ) -> Result<Reply> {
        let ids = prompt.encode(&self.tok)?;
        self.cached_prompt_ids(ids, feats, messages, on_delta)
    }

    /// The engine's own conversation going on ([`Engine::send`] with a format that renders
    /// whole conversations) is a prompt as any other: with `prompt_reuse=exact` it keeps the
    /// cache up to the previous prompt's cut and reads the last reply again.
    fn cached_prompt_ids(
        &mut self,
        ids: Vec<u32>,
        feats: &[mm::MmFeature],
        messages: Option<&[Message]>,
        on_delta: &mut dyn FnMut(&Delta) -> Flow,
    ) -> Result<Reply> {
        if ids.is_empty() {
            bail!("empty prompt");
        }
        let media = self.turn_media(&ids, feats)?;
        let reply = self.cached_run(ids, media, messages, None, on_delta)?;
        // A raw completion can reuse a chat prefix without starting over.
        // Its tokens now replace the chat, including any pending calls.
        if messages.is_none() {
            self.session = SessionMessages::default();
        }
        Ok(reply)
    }

    /// The soft tokens `feats` at their placeholders in `ids`.
    fn turn_media(&self, ids: &[u32], feats: &[mm::MmFeature]) -> Result<TurnMedia> {
        Ok(if feats.is_empty() {
            TurnMedia::default()
        } else {
            TurnMedia {
                overrides: mm::overrides(ids, feats, self.info.hidden_size)?,
                spans: mm::vision_spans(ids, feats)?,
                marks: mm::soft_token_marks(ids, feats)?,
            }
        })
    }

    /// A turn appended to the engine's own conversation ([`Engine::send`] and
    /// [`Engine::send_tool_results`] with a format that writes a turn after the context):
    /// `prompt` is the turn, `first` the message of a conversation's first turn, `turns` the
    /// turns once it is fed.
    ///
    /// With `prompt_reuse=exact` the conversation going on is a prompt as any other. Its
    /// passes are those the session read its prompts in ([`Engine::passes`]: the first
    /// prompt's, cut after the head its conversations share and before its last token, then
    /// each later turn's), and what the turn keeps of the cache ends where the last of them
    /// did, before the previous prompt's last token: that token, the reply after it (whose
    /// entries the decoding kernels computed) and the new turn are read as a prompt, in
    /// passes of the engine's chunk and a last one-token step. The reply is then the one of an
    /// engine that held nothing and reads the same tokens in the same passes: for a
    /// conversation whose replies come back as the model wrote them, what [`Engine::chat`]
    /// gives for its messages.
    ///
    /// The turn goes after the whole cache, as with `prompt_reuse=any`, when the session
    /// cannot go back to the end of one of its prompt passes (no checkpoint left of one:
    /// `prompt_checkpoints=0`, a restored snapshot of a session with recurrent state), when
    /// the context did not come from prompts read here ([`Engine::complete`], a snapshot
    /// without its passes), when what would be read again holds attachments' soft tokens
    /// (only their identities are kept) and with interventions active.
    pub(super) fn append_turn(
        &mut self,
        prompt: &chat::Prompt,
        feats: &[mm::MmFeature],
        first: Option<&Message>,
        turns: usize,
        on_delta: &mut dyn FnMut(&Delta) -> Flow,
    ) -> Result<Reply> {
        let turn = prompt.encode(&self.tok)?;
        let think = self.config.think && !(self.whole_conversations() && self.config.task.is_some());
        let base = self.context_len();
        let exact = self.exact_reuse
            && !self.whole_conversations()
            && self.info.coreml.is_none()
            && self.iv.spec.is_none()
            && self.history.len() == base
            && self.lm.feeds_parts()
            && (self.lm.truncatable() || self.lm.checkpoints());
        if exact && !turn.is_empty() {
            if let (0, None, Some(first)) = (base, self.unfed, first) {
                let media = self.turn_media(&turn, feats)?;
                return self.cached_run(turn, media, Some(std::slice::from_ref(first)), None, on_delta);
            }
            // (The latest end of a prompt pass the session goes back to.)
            let back = self.passes.iter().rev().copied().find(|&p| p < base && self.lm.reachable(p) == p);
            // (0: the session's first prompt was read whole, without a cut; so is this one.)
            if back.is_some_and(|b| self.history_media.iter().all(|m| m.0 < b)) {
                let mut ids = self.history.clone();
                ids.extend(self.unfed);
                let at = ids.len();
                let new = self.turn_media(&turn, feats)?;
                ids.extend(turn);
                let mut marks = self.history_media.clone();
                marks.extend(new.marks.iter().map(|&(p, h)| (p + at, h)));
                let media = TurnMedia {
                    overrides: new.overrides.into_iter().map(|(p, e)| (p + at, e)).collect(),
                    spans: new.spans.into_iter().map(|(p, h, w)| (p + at, h, w)).collect(),
                    marks,
                };
                self.chat_ids = Some(self.history.clone());
                return self.cached_run(ids, media, None, Some(turns), on_delta);
            }
        }
        let reply = self.turn_ids(turn, feats, think)?.finish(self, on_delta)?;
        self.turns = turns;
        Ok(reply)
    }

    /// [`Engine::cached_prompt_ids`] with the soft tokens placed. `session`: the prompt is the
    /// engine's own conversation with a turn appended ([`Engine::append_turn`]; the turns once
    /// it is fed), cut where the session's prompt passes ended.
    fn cached_run(
        &mut self,
        ids: Vec<u32>,
        media: TurnMedia,
        messages: Option<&[Message]>,
        session: Option<usize>,
        on_delta: &mut dyn FnMut(&Delta) -> Flow,
    ) -> Result<Reply> {
        // With other sessions of the model: what follows runs in the group's turns.
        // (Waiting turns go to the shortest prompts first: what this one has left, as far as
        // the cache in memory goes.)
        let fresh = ids.len()
            - self
                .chat_ids
                .as_ref()
                .map_or(0, |c| c.iter().zip(&ids).take_while(|(a, b)| a == b).count());
        // (Whatever way the request ends, its note of a pass left to the host is not the
        // thread's next request's: `crate::batch::on_host`. One left by the model's load on
        // this thread is this request's: it is the reason its passes are the host's.)
        struct HostNote;
        impl Drop for HostNote {
            fn drop(&mut self) {
                crate::batch::take_on_host();
            }
        }
        let _host = HostNote;
        let group = self.group.clone();
        let _member = group.as_ref().map(|g| crate::batch::join(g, fresh));
        // The requests that wait with this one read what their prompts start with once
        // (`crate::prompt_share`): it says what it is about to read before it waits.
        let sharing = group.as_ref().filter(|g| {
            g.options().prompt_share > 0 && self.exact_reuse && self.lm.snapshots() && self.iv.spec.is_none() && !self.iv.edited
        });
        let mut ticket = sharing.map(|g| g.share().wait(&self.fingerprint, &ids, crate::batch::member_id()));
        crate::batch::ensure_turn();
        // Where a session takes room in a device's memory as it grows (Inkling-2 on CUDA), the
        // place was given before the prompt was tokens: the room for all of it is asked now,
        // and a request whose prompt does not fit beside the running ones waits here, before
        // reading it, rather than reading it and replying on the CPU.
        crate::batch::watch(&self.cancel);
        if !self.lm.expect_device(ids.len()) {
            bail!("the request was cancelled while it waited for room on the device");
        }
        let turns = session.unwrap_or_else(|| messages.map_or(0, |ms| ms.iter().filter(|m| m.role == Role::User).count().max(1)));
        // (DeepSeek's encoders close the thinking of a reply given to continue.)
        let whole = messages.is_some() && self.whole_conversations();
        let closed = whole && messages.is_some_and(|ms| ms.last().is_some_and(|m| m.role == Role::Assistant));
        // (Nor does the answer to a task have reasoning: the prompt then ends on the task's
        // token, which no text of a message is tokenized as.)
        let task = whole
            && chat::Task::ALL
                .iter()
                .any(|t| ids.last().is_some_and(|&l| self.tok.added_token_to_id(t.token()) == Some(l)));
        let think = (messages.is_some() || session.is_some()) && self.config.think && !closed && !task;
        // (No chat template: a raw continuation, read from where its prompt ends.)
        let raw = messages.is_none() && session.is_none();
        self.thought = think;
        // (Set once the prompt is fed: the cache may start over on the way.)
        let reminded = whole
            && (self.config.latest_reminder.is_some() || messages.is_some_and(|ms| ms.iter().any(|m| m.role == Role::LatestReminder)));
        if self.iv.spec.is_some() {
            // Hooks can depend on the prompt/generation boundary, and inspection needs every
            // position. Keep the whole prompt together for calibration before the first pass.
            self.start_over();
            generate::report_prompt_known(ids.len(), 0);
            let mut turn = self.turn_prepared(ids, media, think)?;
            if raw {
                turn = turn.raw(Vec::new());
            }
            let reply = turn.finish(self, on_delta)?;
            self.turns = turns;
            self.reminded = reminded;
            return Ok(reply);
        }
        // Attachments' soft tokens are reused where the cache holds the same ones (their
        // identities, `media.marks`, match). Except with Qwen's M-RoPE spans, whose position
        // tables are the session's: prompts with soft tokens in the reused part start over.
        let spans = !media.spans.is_empty();
        let first_soft = media.marks.first().map_or(usize::MAX, |m| m.0);
        let marks_before = |b: usize| &media.marks[..media.marks.partition_point(|m| m.0 < b)];
        let truncatable = self.lm.truncatable();
        let common = |c: &[u32]| c.iter().zip(&ids).take_while(|(a, b)| a == b).count();
        // What the cache in memory saves: all of it when the conversation extends it, else the
        // common prefix as far as the cache can be cut back (models without recurrent state: all
        // of it; Inkling-2, DeepSeek V4, Qwen3.5: to a checkpoint, see `prompt_checkpoints`).
        //
        // With `prompt_reuse=exact` (the default) only up to a place the prompt is cut at
        // (`PromptCuts`) that the cache's entries were read to in the prompt's own passes
        // (`Engine::passes`): what is kept is then what a session that held nothing computes.
        // (A session whose state goes back neither to any position nor to a checkpoint, a
        // Qwen model's with an MTP head and no recurrent layers, keeps what it kept before.)
        let exact = self.exact_reuse && self.lm.feeds_parts() && (truncatable || self.lm.checkpoints());
        let cut = exact || self.lm.checkpoints() || (self.pcache.is_some() && !truncatable);
        let shared = messages.filter(|_| cut).map_or(0, |ms| self.shared_prefix_len(ms, &ids));
        // (The soft tokens a pass holds whole runs of: Gemma's images.)
        let mut soft: Vec<usize> = match exact && self.lm.soft_runs_whole() {
            true => media.overrides.iter().map(|o| o.0).collect(),
            false => Vec::new(),
        };
        soft.sort_unstable();
        let chunk = self.pass_chunk();
        // (No cut with fewer tokens before it: `generate::prompt_cuts_min`.)
        let min = self.cut_min.min(chunk);
        let limit = spans.then_some(first_soft);
        let mut cuts = match session {
            Some(_) => PromptCuts::session(&self.passes, ids.len(), limit, chunk, soft.clone()),
            None => PromptCuts::new(shared, ids.len(), limit, messages.filter(|_| exact), chunk, soft.clone()),
        };
        cuts.min = min;
        // (Nothing of a session a device computed before it was taken out of use.)
        let mut skip = match self.chat_ids.take() {
            Some(c) if self.context_len() == c.len() && !self.device_left() => {
                let n = crate::snapshot::media_agree(self.session_media(), &media.marks, common(&c));
                if exact {
                    let (passes, keys) = (std::mem::take(&mut self.passes), std::mem::take(&mut self.pass_keys));
                    let at = cuts.kept(self, &ids, &passes, &keys, (n.min(ids.len() - 1), n), &|p| {
                        self.lm.reachable(p) == p
                    });
                    (self.passes, self.pass_keys) = (passes, keys);
                    at
                } else if n == c.len() && n < ids.len() {
                    n
                } else {
                    self.lm.reachable(n.min(ids.len() - 1))
                }
            }
            _ => 0,
        };
        if spans && skip > first_soft {
            skip = 0;
        }
        // A state another session of the model kept for the requests waiting with this one,
        // by the same rule: up to a cut of this prompt it was read to in this prompt's passes.
        let mut lent: Option<(Arc<crate::prompt_share::State>, usize)> = None;
        if let Some(g) = sharing.filter(|_| exact) {
            for st in g.share().states(&self.fingerprint) {
                let n = crate::snapshot::media_agree(&st.media, &media.marks, common(&st.tokens));
                let whole = |p: usize| truncatable || p == st.tokens.len();
                let at = cuts.kept(self, &ids, &st.passes, &st.pass_keys, (n.min(ids.len() - 1), n), &whole);
                if at > skip.max(lent.as_ref().map_or(0, |l| l.1)) && !(spans && at > first_soft) {
                    lent = Some((st, at));
                }
            }
        }
        // A different session may have the entire prompt in memory
        // while a disk snapshot covers only the system message. Prefer
        // memory for equal coverage and avoid a directory scan when a
        // longer prefix cannot help.
        let in_memory = lent.as_ref().map_or(skip, |l| l.1);
        // A stored snapshot that saves more (when another cache of the directory removed the
        // one found since this one indexed it: from the directory read again).
        let mut stored = None;
        let mut pcache = self.pcache.take();
        for again in [false, true] {
            let Some(pc) = pcache.as_mut() else { break };
            // Reading a whole snapshot for a few shared template tokens can cost
            // much more than feeding them. Apply the automatic cache's minimum
            // to the extra work saved over the in-memory prefix too.
            let min_gain = if truncatable && pc.is_default() {
                self.pcache_min.max(1)
            } else {
                1
            };
            if (ids.len() - 1).saturating_sub(in_memory) < min_gain {
                break;
            }
            if again {
                pc.rescan();
            } else {
                pc.refresh();
            }
            // (`exact`: up to a cut of the prompt the snapshot was read to in the prompt's
            // passes; a state that cannot be cut back, all of it or nothing.)
            let best = if exact {
                pc.best_by(&self.fingerprint, |e| {
                    let n = crate::snapshot::media_agree(&e.media, &media.marks, common(&e.tokens));
                    let whole = |p: usize| truncatable || p == e.tokens.len();
                    cuts.kept(self, &ids, &e.passes, &e.pass_keys, (n.min(ids.len() - 1), n), &whole)
                })
            } else {
                pc.best(&self.fingerprint, &ids, &media.marks, truncatable)
            };
            match best.filter(|(_, n)| n.saturating_sub(in_memory) >= min_gain && !(spans && *n > first_soft)) {
                Some((e, n)) if e.path.is_file() => {
                    stored = Some((e.path.clone(), n));
                    break;
                }
                Some(_) => continue,
                None => break,
            }
        }
        self.pcache = pcache;
        let mut restored = 0;
        if let Some((st, n)) = lent.filter(|_| stored.is_none()) {
            self.flush_prompt_cache_logged();
            let t0 = Instant::now();
            match self.read_snapshot_bytes(
                st.bytes.clone(),
                Restore::Prefix(CachedPrefix {
                    tokens: &ids[..n],
                    media: &media.marks,
                }),
            ) {
                Ok(len) => {
                    debug_assert_eq!(len, n);
                    skip = n;
                    restored = n;
                    self.stats.restore_secs = t0.elapsed().as_secs_f64();
                    if let Some(g) = sharing {
                        g.share().restored();
                    }
                    if crate::batch::trace() {
                        eprintln!(
                            "[prompt share: {n} tokens another request read, restored in {:.2} ms]",
                            self.stats.restore_secs * 1e3
                        );
                    }
                }
                Err(e) => {
                    eprintln!("[prompt share: {e:#}]");
                    skip = 0;
                }
            }
        } else if let Some((path, n)) = stored {
            self.flush_prompt_cache_logged();
            let t0 = Instant::now();
            match self.read_snapshot(
                &path,
                Restore::Prefix(CachedPrefix {
                    tokens: &ids[..n],
                    media: &media.marks,
                }),
            ) {
                Ok(len) => {
                    if let Some(pc) = &mut self.pcache {
                        pc.touch(&path);
                    }
                    debug_assert_eq!(len, n);
                    skip = n;
                    restored = n;
                    self.stats.restore_secs = t0.elapsed().as_secs_f64();
                }
                Err(e) => {
                    eprintln!("[prompt cache: {e:#}]");
                    if let Some(pc) = &mut self.pcache {
                        pc.remove(&path);
                    }
                    skip = 0;
                }
            }
        } else if skip > 0 && skip < self.context_len() {
            self.flush_prompt_cache_logged();
            if self.lm.cut_to(skip) {
                self.truncate_history(skip);
            } else {
                skip = 0;
            }
        }
        if skip == 0 {
            self.flush_prompt_cache_logged();
            // (In the session's buffers: the prompt follows.)
            self.start_over();
        }
        // (The cuts from where the cache ends: its last pass ended there, or it is empty.)
        // (A session's conversation going on after its replies: its passes from here on are not
        // a prompt's own, and are not kept as such.)
        let mut cuts_of = exact.then(|| cuts.from(self, &ids, skip));
        // (What names the renderings behind those cuts: the next prompt with one of them
        // knows its cut without rendering the turn again.)
        let cut_keys: Vec<(usize, u64)> = cuts_of.iter().flatten().map(|&b| (b, cuts.key_at(self, b))).collect();
        let own = exact && (skip == 0 || self.passes.last() == Some(&skip));
        let restore_secs = if restored > 0 { self.stats.restore_secs } else { 0.0 };
        // Models with recurrent state cannot cut a snapshot back: store the prefix that every
        // conversation with this system prompt and tools shares, and the whole prompt but its
        // last token (a request sent again, a reply regenerated, or the next turn, whose
        // rendering of this reply differs from the tokens the model wrote: its thinking goes),
        // the first time each is computed (one stored already is marked as used, so that the
        // shared prefix outlives the conversations' larger snapshots). Inkling-2, DeepSeek V4 and
        // Qwen3.5 also keep checkpoints of them in memory, to go back to the next time.
        //
        // A session that keeps checkpoints is fed its prompt in these parts whether or not a
        // checkpoint or a snapshot is taken (`prompt_checkpoints=0`, no prompt cache), as the
        // command line's own loops feed it (`generate::prompt_cuts`, one function for both):
        // a pass's kernels follow from its length, so the passes are part of the result.
        //
        // With `prompt_reuse=exact` every session of a family the engine feeds in parts is: the
        // prompt's passes are then the prompt's own (`PromptCuts::from`), and what the next
        // prompt keeps of them is what it would compute.
        let (cached, mut pre_secs) = (skip, 0.0);
        generate::report_prompt_known(ids.len(), cached);
        let cut = self.lm.checkpoints();
        let checkpoints = self.checkpoints > 0 && cut;
        let in_parts = exact || cut;
        if (self.pcache.is_some() && !truncatable) || in_parts {
            let parts = match exact {
                true => cuts_of.take().unwrap_or_default(),
                false => generate::prompt_cuts_min(shared, &[], skip, ids.len(), spans.then_some(first_soft), min),
            };
            // A session with checkpoints takes one more between the last two cuts, where the
            // last pass before the last cut ends when the part is read in several: a prompt
            // that grows at its end (a raw completion read again with more text, a long last
            // message edited near its end) goes back to it, where its only place was the cut
            // before, a chunk or more of tokens earlier. One more checkpoint is kept for it
            // (`EngineOptions::prompt_checkpoints` + 1 at most), and as long as the session
            // stands on one: the cap's rule is the sessions' own (the lowest and the newest
            // stay).
            let mid = match parts.last() {
                Some(&last) if exact && checkpoints => {
                    let from = parts.iter().rev().nth(1).map_or(skip, |&p| p.max(skip));
                    let ends = generate::pass_ends(from, last, chunk, &soft);
                    ends.len().checked_sub(2).map(|i| ends[i])
                }
                _ => None,
            };
            let at_pass = exact && checkpoints && skip > 0 && !parts.contains(&skip);
            let cap = self.checkpoints + usize::from(mid.is_some() || at_pass);
            let last = parts.last().copied();
            // (What the session holds already, for the requests that wait with this one.)
            if let (Some(g), Some(t)) = (sharing, &ticket) {
                self.lend(g, t, &ids, skip, last.is_some_and(|l| l > skip));
            }
            let parts = parts.into_iter().flat_map(move |b| {
                let between = mid.filter(|_| Some(b) == last);
                between.map(|m| (m, false)).into_iter().chain(std::iter::once((b, true)))
            });
            for (b, is_cut) in parts {
                let covering = match &self.pcache {
                    Some(pc) if !truncatable && is_cut => pc
                        .covering(&self.fingerprint, &ids[..b], marks_before(b), false)
                        .map(|e| e.path.clone()),
                    _ => None,
                };
                if let (Some(path), Some(pc)) = (&covering, &mut self.pcache) {
                    pc.touch(path);
                }
                let store = is_cut && self.pcache.is_some() && !truncatable && b > skip && b >= self.pcache_min && covering.is_none();
                let checkpoint = checkpoints && !self.lm.has_checkpoint(b);
                if !store && !checkpoint && !in_parts {
                    continue;
                }
                let _run = run_lock();
                if b > skip {
                    let over: Vec<(usize, Vec<f32>)> = media
                        .overrides
                        .iter()
                        .filter(|o| o.0 >= skip && o.0 < b)
                        .map(|(p, e)| (p - skip, e.clone()))
                        .collect();
                    let t = Instant::now();
                    self.lm.prefill_only(&ids[skip..b], self.prefill_chunk, &over, b <= shared)?;
                    pre_secs += t.elapsed().as_secs_f64();
                    self.history.extend_from_slice(&ids[skip..b]);
                    self.history_media.extend(media.marks.iter().filter(|m| m.0 >= skip && m.0 < b));
                    if own {
                        // (Where the part's passes ended: `generate::prefill` cuts it there.)
                        self.passes.extend(generate::pass_ends(skip, b, chunk, &soft));
                    }
                    skip = b;
                    self.chat_ids = None;
                    if own {
                        match cut_keys.iter().find(|k| k.0 == b) {
                            Some(&k) if k.1 != 0 => self.pass_keys.push(k),
                            _ => {}
                        }
                    }
                }
                if checkpoint {
                    self.lm.checkpoint(cap);
                }
                let snapshot = match (is_cut, sharing, &ticket) {
                    (true, Some(g), Some(t)) => self.lend(g, t, &ids, b, Some(b) != last),
                    _ => None,
                };
                if store && let Err(e) = self.store_snapshot_from(snapshot.as_deref()) {
                    eprintln!("[prompt cache: {e:#}]");
                }
            }
        }
        // (The prompt is this session's now but for its end: no state is kept for it.)
        drop(ticket.take());
        // A prompt without a cut is read whole below, its last token in the pass: nothing of it
        // is a prompt pass's to keep, and the session's conversation going on starts over as it
        // did (`Engine::append_turn`).
        if exact && skip == 0 {
            self.passes = vec![0];
        }
        #[cfg(test)]
        {
            self.cut_renders = cuts.rendered;
        }
        // The cache ends where the conversation's tokens are fed from: the token the last reply
        // stopped on, if any, is among them.
        self.unfed = None;
        // Prompt parts fed above count as fed.
        let pre = (skip - cached, pre_secs);
        let mut turn = self.turn_prepared(ids[skip..].to_vec(), media.from(skip), think)?;
        if raw {
            turn = turn.raw(ids[..skip].to_vec());
        }
        let mut reply = turn.finish(self, on_delta)?;
        reply.stats.cached_tokens = cached;
        reply.stats.prompt_tokens += pre.0;
        reply.stats.prefill_secs += pre.1;
        reply.stats.restored_tokens = restored;
        reply.stats.restore_secs = restore_secs;
        reply.stats.host = crate::batch::take_on_host();
        self.stats = reply.stats.clone();
        // The conversation with the reply, to store before the cache moves on: for models whose
        // snapshots are cut back to any prefix. Others could only use it when the next prompt
        // has the reply as the model wrote it (its thinking: not with most clients), and the
        // whole prompt but its last token is stored already.
        // (Not a prompt read whole, without a cut: nothing of its snapshot would be kept.)
        if self.pcache.is_some() && truncatable && self.passes != [0] {
            self.pcache_pending = true;
        }
        // The cache holds the prompt and the reply up to the tokens the model has not run (the
        // one it stopped on, at least).
        let (mut fed, ctx) = (ids, self.context_len());
        fed.extend_from_slice(&reply.tokens);
        self.chat_ids = (fed.len() - reply.tokens.len() <= ctx && ctx <= fed.len()).then(|| {
            fed.truncate(ctx);
            fed
        });
        self.turns = turns;
        self.reminded = reminded;
        Ok(reply)
    }

    /// Keeps the session's state for the other waiting requests of the model whose prompts
    /// start with the `at` first tokens of `ids` (`crate::prompt_share`), when the session
    /// stands there after passes that are the prompt's own, some request waits for it and the
    /// memory allows; those requests are told what they have left to read. `more`: the
    /// session reads on to a later cut of this prompt.
    fn lend(
        &self,
        g: &crate::batch::Group,
        ticket: &crate::prompt_share::Ticket<'_>,
        ids: &[u32],
        at: usize,
        more: bool,
    ) -> Option<Arc<[u8]>> {
        /// Under this many tokens a state is not worth its copies (the recurrent states of a
        /// Qwen3.8-27B session are 150 MB whatever the tokens).
        const MIN: usize = 16;
        if at < MIN || self.context_len() != at || self.history.len() != at || self.passes.last() != Some(&at) {
            return None;
        }
        let share = g.share();
        let wanted = share.wanted(ticket, &self.fingerprint, ids, at, more);
        if wanted.is_empty() {
            return None;
        }
        let cap = crate::platform::available_memory()
            .map_or(u64::MAX, |a| a / 8)
            .min(g.options().prompt_share);
        let room = cap.saturating_sub(share.bytes() as u64);
        let t0 = Instant::now();
        let bytes = match self.shared_snapshot(room, None) {
            Ok(Some(b)) => b,
            Ok(None) => {
                if crate::batch::trace() {
                    eprintln!(
                        "[prompt share: {at} tokens not kept for {} requests, {} MB of {} MB available]",
                        wanted.len(),
                        room >> 20,
                        cap >> 20
                    );
                }
                return None;
            }
            Err(e) => {
                eprintln!("[prompt share: {e:#}]");
                return None;
            }
        };
        if crate::batch::trace() {
            eprintln!(
                "[prompt share: {at} tokens kept for {} waiting requests, {} MB in {:.2} ms]",
                wanted.len(),
                bytes.len() >> 20,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        share.publish(crate::prompt_share::State {
            model: self.fingerprint.clone(),
            tokens: ids[..at].to_vec(),
            media: self.session_media().to_vec(),
            passes: self.passes.clone(),
            pass_keys: self.pass_keys.clone(),
            bytes: bytes.clone(),
        });
        for (member, left) in wanted {
            if let Some(m) = member {
                g.set_remaining_of(m, left);
            }
        }
        Some(bytes)
    }

    /// Stores a pending conversation snapshot, reporting a failure on stderr (the request goes
    /// on without it).
    fn flush_prompt_cache_logged(&mut self) {
        if let Err(e) = self.flush_prompt_cache() {
            eprintln!("[prompt cache: {e:#}]");
        }
    }

    /// [`crate::tools::default_system_prompt`] of a conversation that starts now, for the tools
    /// declared.
    pub(crate) fn fresh_default_system(&self) -> String {
        let _date = self.dated_now();
        crate::tools::default_system_prompt(!self.config.tools.is_empty())
    }

    /// The default system prompt of `messages`, with the date of their conversation
    /// ([`Engine::conversation_time`]).
    fn default_system(&self, messages: &[Message]) -> String {
        // (An earlier turn rendered for its cut: its conversation's.)
        if let Some(text) = &self.media_texts.lock().unwrap_or_else(|e| e.into_inner()).2 {
            return text.clone();
        }
        let _date = self.dated(messages);
        crate::tools::default_system_prompt(!self.config.tools.is_empty())
    }

    /// The time the conversation of `messages` is dated with: the one kept for it when it is
    /// past its first turn ([`ConversationDates`]: the time of its first turn, on this engine,
    /// one of its forks or, with a prompt cache, an earlier engine of the directory), else
    /// the one its caller knows it by ([`Engine::set_conversation_time`]), else now
    /// ([`EngineOptions::prompt_clock`]).
    fn conversation_time(&self, messages: &[Message]) -> i64 {
        ConversationDates::lookup(&self.dates, &self.config.system, messages)
            .or(self.conversation_time)
            .unwrap_or_else(|| self.clock.now())
    }

    /// Dates the prompts rendered on this thread while the guard lives as the conversation of
    /// `messages` is ([`Engine::conversation_time`]; within a conversation that is dated
    /// already, as that one).
    pub(super) fn dated(&self, messages: &[Message]) -> crate::clock::PromptDated {
        crate::clock::prompt_dated_with(|| self.conversation_time(messages))
    }

    /// Dates the prompts of a conversation that starts now ([`Engine::send`]'s first turn).
    pub(super) fn dated_now(&self) -> crate::clock::PromptDated {
        crate::clock::prompt_dated(self.conversation_time.unwrap_or_else(|| self.clock.now()))
    }

    /// Before a call renders and runs `messages`: [`Engine::dated`], and the date is kept for
    /// the conversation's next turns ([`ConversationDates`]), so that a conversation has one
    /// prompt, and its cache, across a change of date. A conversation at its first turn is a
    /// new one and takes today's date; one that opens as an earlier one did then goes on with
    /// the date of the latest such first turn, unless more of it is known (its latest request,
    /// or that request with its reply as the model wrote it).
    fn date_conversation(&mut self, messages: &[Message]) -> (i64, u64, crate::clock::PromptDated) {
        let keys = ConversationDates::keys(&self.config.system, messages);
        let (first, continued) = ConversationDates::opening(messages);
        let mut dates = self.dates.lock().unwrap_or_else(|e| e.into_inner());
        let secs = if continued { dates.find(&keys) } else { None }
            .or(self.conversation_time)
            .unwrap_or_else(|| self.clock.now());
        if let Some(&opening) = first.checked_sub(1).and_then(|i| keys.get(i)) {
            // (The first turn of a conversation that goes on keeps the date it has: another
            // conversation may have opened so since.)
            if continued && dates.kept.contains_key(&opening) {
                dates.touch(opening);
            } else {
                dates.keep(opening, secs);
            }
        }
        if continued && let Some((&whole, earlier)) = keys.split_last() {
            // (Its earlier requests are known by this one from now on.)
            for k in &earlier[first..] {
                dates.remove(*k);
            }
            dates.keep(whole, secs);
        }
        drop(dates);
        // (What the caller knew was of this conversation.)
        self.conversation_time = None;
        let request = keys
            .last()
            .copied()
            .unwrap_or_else(|| ConversationDates::system_key(&self.config.system));
        (secs, request, crate::clock::prompt_dated(secs))
    }

    /// After the reply to `messages`: the conversation with that reply is known too (a client
    /// that sends the reply back as it was given tells its conversation from another that
    /// opened with the same messages on another day).
    fn date_reply(&mut self, request: u64, reply: &Reply, secs: i64) {
        let key = ConversationDates::next_key(request, Role::Assistant, &reply.text);
        self.dates.lock().unwrap_or_else(|e| e.into_inner()).keep(key, secs);
    }

    /// The time (seconds since the Unix epoch) the next conversation run ([`Engine::chat`],
    /// [`Engine::send`]) is dated with when the engine does not know it: what its caller
    /// knows of when it started (a server that takes a conversation another one began).
    /// None, the default: now. A conversation the engine knows keeps its own date.
    pub fn set_conversation_time(&mut self, secs: Option<i64>) {
        self.conversation_time = secs;
    }

    /// The length of the prompt prefix that every conversation with the same system prompt and
    /// tools shares: `ids`' common prefix with the first turn rendered with an empty message.
    pub(super) fn shared_prefix_len(&self, messages: &[Message], ids: &[u32]) -> usize {
        let _date = self.dated(messages);
        shared_prefix_len(self.fmt, &self.tok, &self.config, messages, &|| self.default_system(messages), ids)
    }

    /// The conversation's prompt text and the soft tokens of its attachments, in order.
    #[cfg(test)]
    pub(crate) fn render(&self, messages: &[Message]) -> Result<(String, Vec<mm::MmFeature>)> {
        let (prompt, feats) = self.render_prompt(messages)?;
        Ok((prompt.to_string(), feats))
    }

    /// The conversation's prompt (its text in parts: what the user, the tools and the system
    /// prompt say is marked as such for the formats that tell it from their own tokens) and the
    /// soft tokens of its attachments, in order.
    pub(crate) fn render_prompt(&self, messages: &[Message]) -> Result<(chat::Prompt, Vec<mm::MmFeature>)> {
        let _date = self.dated(messages);
        if self.whole_conversations() {
            return self.render_conversation(messages);
        }
        self.check_format_options()?;
        let mut feats = Vec::new();
        let prompt = render_turns(self.fmt, &self.config, messages, &|| self.default_system(messages), &mut |media| {
            let (text, f) = self.prepare_media(media)?;
            feats.extend(f);
            Ok(text)
        })?;
        Ok((prompt, feats))
    }

    /// Whether the chat format renders a conversation as a whole
    /// ([`ChatFormat::conversation_prompt`]: DeepSeek V4 / V4.1).
    pub(crate) fn whole_conversations(&self) -> bool {
        self.fmt.conversation_prompt(&chat::Conversation::default()).is_some()
    }

    /// [`Engine::render_prompt`] for a format that renders a conversation as a whole
    /// ([`render_conversation`]).
    fn render_conversation(&self, messages: &[Message]) -> Result<(chat::Prompt, Vec<mm::MmFeature>)> {
        let mut feats = Vec::new();
        let prompt = render_conversation(self.fmt, &self.config, messages, &|| self.default_system(messages), &mut |media| {
            let (text, f) = self.prepare_media(media)?;
            feats.extend(f);
            Ok(text)
        })?;
        Ok((prompt, feats))
    }
}

/// The prompt of a conversation for a format that renders it turn by turn (the methods of
/// [`ChatFormat`] one after the other): the system messages joined into the system prompt, then
/// each turn. `default_system`: the default system prompt; `media`: the placeholders of a
/// message's attachments (called in the order of the prompt).
pub(crate) fn render_turns(
    fmt: &dyn ChatFormat,
    c: &ChatConfig,
    messages: &[Message],
    default_system: &dyn Fn() -> String,
    media: &mut dyn FnMut(&Attachments) -> Result<String>,
) -> Result<chat::Prompt> {
    let think = c.think;
    if messages.iter().any(|m| m.role == Role::LatestReminder) {
        bail!("this model's chat format has no latest_reminder message");
    }
    if messages.iter().any(|m| m.task.is_some()) {
        bail!("this model's chat format has no task tokens");
    }
    let sys: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == Role::System)
        .map(|m| m.content.as_str())
        .collect();
    let system = if sys.is_empty() {
        match &c.system {
            SystemPrompt::Default => Some(default_system()),
            SystemPrompt::None => None,
            SystemPrompt::Text(t) => Some(t.clone()),
        }
    } else {
        Some(sys.join("\n\n"))
    };
    let rest: Vec<&Message> = messages.iter().filter(|m| m.role != Role::System).collect();
    // (The replies after it are the current tool loop's.)
    let last_user = rest.iter().rposition(|m| m.role == Role::User);
    let mut text = chat::Prompt::new();
    let mut started = false;
    let mut i = 0;
    while i < rest.len() {
        let m = rest[i];
        if m.role != Role::User && !m.media.is_empty() {
            bail!("attachments go in user messages");
        }
        // (The last turn was tool results: their generation prompt ends the text.)
        let results = i > 0 && rest[i - 1].role == Role::Tool;
        // What opened the reply's thinking after them is taken back: no reply is generated
        // there, a past one or a user message follows (Gemma 4's `<|channel>thought\n`).
        if results && let Some(open) = results_thinking_open(fmt, think) {
            text.strip_suffix(&open);
        }
        match m.role {
            Role::User => {
                let mut content = chat::Prompt::new();
                while i < rest.len() && rest[i].role == Role::User {
                    let mm_text = media(&rest[i].media)?;
                    if !content.is_empty() {
                        content.push_literal("\n\n");
                    }
                    content.append(&user_content(fmt, rest[i], &mm_text)?);
                    i += 1;
                }
                if started {
                    // After tool results whose turn the generation prompt follows: the new
                    // turn in its place (no reply came); after results that are a message of
                    // their own, the new turn. After a reply (or results in the model's turn):
                    // its stop token, then the new turn.
                    let follows = results
                        && (!fmt.results_in_model_turn() || results_generation_prompt(fmt, think).is_some_and(|g| text.strip_suffix(&g)));
                    if !follows {
                        text.append(&fmt.end_of_model_turn_prompt());
                    }
                    text.append(&fmt.user_turn_prompt(&content, think));
                } else {
                    text = fmt.first_turn_prompt(system.as_deref(), think, &c.tools, &content);
                    started = true;
                }
            }
            Role::Assistant => {
                if !started {
                    bail!("the conversation must start with a user message (after the system messages)");
                }
                // A reasoning the format's template keeps for this reply, after the generation
                // prompt of thinking mode (in its place when thinking is off).
                let current = last_user.is_none_or(|u| i > u);
                let kept = m
                    .reasoning
                    .as_deref()
                    .filter(|r| !r.trim().is_empty())
                    .and_then(|r| fmt.assistant_text_reasoned(r, &m.content, &m.tool_calls, current, think));
                match kept.filter(|_| think || thinking_generation_prompt(fmt, &mut text)) {
                    Some(r) => text.push_template(&r),
                    None => text.append(&fmt.assistant_prompt_after(&m.content, &m.tool_calls, think)),
                }
                i += 1;
            }
            Role::Tool => {
                let prev = (i > 0).then(|| rest[i - 1]);
                if !prev.is_some_and(|p| p.role == Role::Assistant && !p.tool_calls.is_empty()) {
                    bail!("tool messages must follow an assistant message with tool calls");
                }
                let mut results = Vec::new();
                while i < rest.len() && rest[i].role == Role::Tool {
                    let r = rest[i];
                    let name = r.name.clone().unwrap_or_else(|| {
                        // Unnamed results answer the calls in order.
                        let calls = &prev.unwrap().tool_calls;
                        calls[results.len().min(calls.len() - 1)].name.clone()
                    });
                    results.push(ToolResult {
                        name,
                        content: r.content.clone(),
                    });
                    i += 1;
                }
                let t = fmt.tool_results_prompt(&results, think);
                if t.is_empty() {
                    bail!("this model's chat format has no tool calling");
                }
                text.append(&t);
            }
            Role::System | Role::LatestReminder => unreachable!(),
        }
    }
    if !started {
        bail!("the conversation has no user message");
    }
    Ok(text)
}

/// The prompt of a conversation for a format that renders it as a whole
/// ([`ChatFormat::conversation_prompt`]): the messages as they stand (a system message among the
/// others, a reminder, a past reply's reasoning, a message's task, a round's results in the
/// order of its calls), for the format to place. `default_system`: the default system prompt;
/// `media`: the placeholders of a message's attachments (called in the order of the prompt).
///
/// [`ChatConfig::latest_reminder`] stands after the system messages that open a conversation
/// which has no reminder of its own, and [`ChatConfig::task`] is the task of the user messages
/// that have none.
pub(crate) fn render_conversation(
    fmt: &dyn ChatFormat,
    c: &ChatConfig,
    messages: &[Message],
    default_system: &dyn Fn() -> String,
    media: &mut dyn FnMut(&Attachments) -> Result<String>,
) -> Result<chat::Prompt> {
    enum Part {
        /// A message taken as it is.
        Message(usize),
        User(chat::Prompt),
        Results(Vec<ToolResult>),
        /// Results with attachments: each one's content in parts.
        Contents(Vec<chat::Prompt>),
        Reminder,
        Task(chat::Task),
    }
    let mut parts = Vec::new();
    let mut started = false;
    let mut reminder = c.latest_reminder.is_some() && messages.iter().all(|m| m.role != Role::LatestReminder);
    let mut i = 0;
    while i < messages.len() {
        let m = &messages[i];
        if !m.media.is_empty() && !(m.role == Role::User || m.role == Role::Tool && fmt.content_blocks().is_some()) {
            bail!(match m.role {
                Role::Tool => "this model's chat format takes no attachments in a tool result",
                _ => "attachments go in user messages (and, for DeepSeek V4.1, in tool results)",
            });
        }
        if m.task.is_some() && !matches!(m.role, Role::User | Role::Assistant) {
            bail!("a task goes on a user or assistant message");
        }
        if reminder && m.role != Role::System {
            parts.push(Part::Reminder);
            reminder = false;
        }
        match m.role {
            Role::System | Role::LatestReminder => {
                parts.push(Part::Message(i));
                i += 1;
            }
            Role::User => {
                let mm_text = media(&m.media)?;
                parts.push(Part::User(user_content(fmt, m, &mm_text)?));
                parts.extend(m.task.or(c.task).map(Part::Task));
                started = true;
                i += 1;
            }
            Role::Assistant => {
                if !started {
                    bail!("the conversation must start with a user message (after the system messages)");
                }
                parts.push(Part::Message(i));
                parts.extend(m.task.map(Part::Task));
                i += 1;
            }
            Role::Tool => {
                let prev = messages[..i]
                    .iter()
                    .rev()
                    .find(|p| !matches!(p.role, Role::System | Role::LatestReminder));
                let Some(prev) = prev.filter(|p| p.role == Role::Assistant && !p.tool_calls.is_empty()) else {
                    bail!("tool messages must follow an assistant message with tool calls");
                };
                let mut round: Vec<&Message> = Vec::new();
                while i < messages.len() && messages[i].role == Role::Tool {
                    round.push(&messages[i]);
                    i += 1;
                }
                // Unnamed results answer the calls in order.
                let calls = &prev.tool_calls;
                let named = |k: usize, r: &Message| r.name.clone().unwrap_or_else(|| calls[k.min(calls.len() - 1)].name.clone());
                if round.iter().all(|r| r.media.is_empty() && r.parts.is_empty()) {
                    let results = round
                        .iter()
                        .enumerate()
                        .map(|(k, r)| (r.call, ToolResult::new(named(k, r), r.content.clone())));
                    parts.push(Part::Results(chat::results_in_call_order(results.collect())));
                } else {
                    // (The attachments in the order of the prompt: that of the calls.)
                    let ordered = chat::results_in_call_order(round.iter().map(|r| (r.call, *r)).collect());
                    let mut contents = Vec::new();
                    for r in ordered {
                        let mm_text = media(&r.media)?;
                        contents.push(user_content(fmt, r, &mm_text)?);
                    }
                    parts.push(Part::Contents(contents));
                }
            }
        }
    }
    if !started {
        bail!("the conversation has no user message");
    }
    let turns: Vec<chat::Turn> = parts
        .iter()
        .map(|p| match p {
            Part::User(p) => chat::Turn::User(p.clone()),
            Part::Results(r) => chat::Turn::ToolResults(r),
            Part::Contents(r) => chat::Turn::ToolContents(r.clone()),
            Part::Reminder => chat::Turn::Reminder(c.latest_reminder.as_deref().unwrap_or_default()),
            Part::Task(t) => chat::Turn::Task(*t),
            Part::Message(i) => {
                let m = &messages[*i];
                match m.role {
                    Role::System => chat::Turn::System(&m.content),
                    Role::LatestReminder => chat::Turn::Reminder(&m.content),
                    _ => chat::Turn::Assistant {
                        content: &m.content,
                        reasoning: m.reasoning.as_deref(),
                        calls: &m.tool_calls,
                    },
                }
            }
        })
        .collect();
    // (System messages in the conversation replace the configured system prompt.)
    let system = if messages.iter().any(|m| m.role == Role::System) {
        None
    } else {
        match &c.system {
            SystemPrompt::Default => Some(default_system()),
            SystemPrompt::None => None,
            SystemPrompt::Text(t) => Some(t.clone()),
        }
    };
    fmt.conversation_prompt(&c.conversation(system.as_deref(), &turns))
        .context("this chat format does not render whole conversations")
}

/// Where the passes over a prompt end: at the places its messages cut it at
/// ([`generate::prompt_cuts_at`]: after the head its conversations share, after each earlier
/// turn's prompt less its last token, and before its own last token), and between two of
/// those every `chunk` tokens ([`generate::pass_ends`]). They follow from the request and the
/// engine's chunk alone.
///
/// The earlier turns' cuts are found by rendering the conversation up to each reply, and only
/// those asked for: the earliest first up to a position ([`PromptCuts::kept`]), the latest
/// first down to one ([`PromptCuts::from`]). A turn whose rendering a session or a snapshot
/// already named ([`Engine::pass_keys`]) is not rendered again.
struct PromptCuts<'a> {
    shared: usize,
    len: usize,
    /// No cut past it (the first soft token of a prompt with position tables of the session's).
    limit: Option<usize>,
    messages: &'a [Message],
    /// The tokens of a pass ([`Engine::pass_chunk`]).
    chunk: usize,
    /// No cut with fewer tokens before it ([`generate::prompt_cuts_min`]).
    min: usize,
    /// The soft tokens whose runs a pass holds whole, ascending ([`generate::pass_end`]).
    soft: Vec<usize>,
    /// The earlier turns: how many messages each one's prompt had, ascending.
    turns: Vec<usize>,
    /// Where each one's prompt ended less its last token, as far as the prompt has it (None:
    /// not rendered yet). `turns[..lo]` and `turns[hi..]` are rendered; the positions grow
    /// with the turns, so those between lie between `at[lo - 1]` and `at[hi]`.
    at: Vec<Option<usize>>,
    lo: usize,
    hi: usize,
    /// What names each earlier turn's rendering, and after them the whole prompt's
    /// ([`PromptCuts::keys`]; 0: nothing does).
    keys: Option<Vec<u64>>,
    /// The conversation's default system prompt (an earlier turn alone would take today's).
    system: Option<String>,
    /// Turns rendered (the others' cuts were known by their keys).
    #[cfg(test)]
    rendered: usize,
}

impl<'a> PromptCuts<'a> {
    /// `messages`: the conversation, for the cuts of its earlier turns (None: a completion, or
    /// a prompt that is not kept by its cuts). `chunk` and `soft`: see the fields.
    fn new(shared: usize, len: usize, limit: Option<usize>, messages: Option<&'a [Message]>, chunk: usize, soft: Vec<usize>) -> Self {
        let messages = messages.unwrap_or(&[]);
        let turns: Vec<usize> = (1..messages.len()).filter(|&j| messages[j].role == Role::Assistant).collect();
        PromptCuts {
            shared,
            len,
            limit,
            messages,
            chunk,
            min: 0,
            soft,
            at: vec![None; turns.len()],
            lo: 0,
            hi: turns.len(),
            turns,
            keys: None,
            system: None,
            #[cfg(test)]
            rendered: 0,
        }
    }

    /// The cuts of the engine's own conversation with a turn appended
    /// ([`Engine::append_turn`]): where the session's prompt passes ended (`passes`, each one
    /// a cut: nothing is rendered) and before the last token.
    fn session(passes: &[usize], len: usize, limit: Option<usize>, chunk: usize, soft: Vec<usize>) -> Self {
        let mut cuts = PromptCuts::new(0, len, limit, None, chunk, soft);
        cuts.turns = vec![0; passes.len()];
        cuts.at = passes.iter().map(|&p| Some(p)).collect();
        (cuts.lo, cuts.hi) = (passes.len(), passes.len());
        cuts
    }

    fn system(&mut self, e: &Engine) -> &str {
        self.system.get_or_insert_with(|| e.default_system(self.messages))
    }

    /// What names the rendering of each earlier turn's prompt (`keys()[i]` for `turns[i]`),
    /// and last of the whole prompt: a hash of everything a rendering is made from (the chat
    /// settings, the default system prompt in effect and the messages), so that two prompts
    /// with the same key for a turn have the same tokens for it, and its cut is where it was
    /// (see [`PromptCuts::render`]). 0 from the first message with attachments on: their
    /// placeholders follow from the files, which are not hashed.
    fn keys(&mut self, e: &Engine) -> &[u64] {
        if self.keys.is_none() {
            let base = format!("{:?}\u{0}{}", e.config, self.system(e));
            self.keys = Some(self.render_keys(base));
        }
        self.keys.as_deref().unwrap_or_default()
    }

    fn render_keys(&self, mut text: String) -> Vec<u64> {
        use std::fmt::Write;
        let mut keys = vec![0; self.turns.len() + 1];
        if self.messages.is_empty() {
            return keys;
        }
        let mut h = crate::snapshot::hash_fast(text.as_bytes());
        let mut from = 0;
        for (key, &j) in keys.iter_mut().zip(self.turns.iter().chain(std::iter::once(&self.messages.len()))) {
            for m in &self.messages[from..j] {
                // Neither this cut nor any later one can have a key
                // after an attachment. Never format decoded frames.
                if !m.media.is_empty() || !m.parts.is_empty() {
                    return keys;
                }
                text.clear();
                write!(text, "{h:016x}\u{0}{m:?}").unwrap();
                h = crate::snapshot::hash_fast(text.as_bytes());
            }
            from = j;
            *key = h.max(1);
        }
        keys
    }

    /// The key of the cut at `p` (0: none): an earlier turn's, or the whole prompt's for the
    /// cut before its last token.
    fn key_at(&mut self, e: &Engine, p: usize) -> u64 {
        if p + 1 == self.len {
            return self.keys(e).last().copied().unwrap_or(0);
        }
        match (0..self.turns.len()).find(|&i| self.at[i] == Some(p)) {
            Some(i) => self.keys(e)[i],
            None => 0,
        }
    }

    /// Finds where turn `i`'s prompt ended, less its last token (which the conversation
    /// renders otherwise once the reply follows: an opened thought), as far as the prompt has
    /// it. `known`: the keys of cuts a session or a snapshot was read to and the positions
    /// they were at, and how many tokens the prompt shares with it (`common`): a turn with
    /// one of those keys has the tokens it had there, so where they agree with the prompt's
    /// past its cut, the cut is the same and nothing is rendered.
    fn render(&mut self, e: &Engine, ids: &[u32], i: usize, known: &[(usize, u64)], common: usize) {
        let key = self.keys(e)[i];
        if key != 0
            && let Some(&(p, _)) = known.iter().find(|k| k.1 == key && k.0 < common)
        {
            self.at[i] = Some(p);
            return;
        }
        // (The attachments' placeholders as the conversation's rendering had them: their
        // towers do not run again, `Engine::media_texts`. And the conversation's default system
        // prompt, where a first turn alone would take today's.)
        let system = self.system(e).to_string();
        {
            let mut texts = e.media_texts.lock().unwrap_or_else(|e| e.into_inner());
            (texts.0, texts.2) = (true, Some(system));
        }
        let prompt = e.render_prompt(&self.messages[..self.turns[i]]);
        {
            let mut texts = e.media_texts.lock().unwrap_or_else(|e| e.into_inner());
            (texts.0, texts.2) = (false, None);
        }
        #[cfg(test)]
        {
            self.rendered += 1;
        }
        let prompt = prompt.ok().and_then(|(p, _)| p.encode(&e.tok).ok());
        self.at[i] = Some(prompt.map_or(0, |p| {
            p.iter().zip(ids).take_while(|(a, b)| a == b).count().min(p.len().saturating_sub(1))
        }));
    }

    /// The cuts of the turns rendered so far, ascending: past the head and before the last
    /// token, each further than the turn before's.
    fn turn_cuts(&self) -> Vec<usize> {
        let mut cuts: Vec<usize> = Vec::new();
        for at in self.at.iter().flatten() {
            if *at > self.shared && at + 1 < self.len && cuts.last().is_none_or(|&c| c < *at) {
                cuts.push(*at);
            }
        }
        cuts
    }

    /// Where the prompt's passes end up to `limit`, ascending, and the first end past it if
    /// any: every earlier turn that could cut the prompt before `limit` is rendered, the
    /// earliest first, until one ends at or past it.
    fn ends_to(&mut self, e: &Engine, ids: &[u32], limit: usize, known: &[(usize, u64)], common: usize) -> Vec<usize> {
        while self.lo < self.hi && (self.lo == 0 || self.at[self.lo - 1].is_none_or(|a| a < limit)) {
            self.render(e, ids, self.lo, known, common);
            self.lo += 1;
        }
        let cuts = generate::prompt_cuts_min(self.shared, &self.turn_cuts(), 0, self.len, self.limit, self.min);
        let (mut ends, mut from) = (Vec::new(), 0);
        for c in cuts {
            ends.extend(generate::pass_ends(from, c, self.chunk, &self.soft));
            from = c;
            if c >= limit {
                break;
            }
        }
        ends
    }

    /// How much of entries read in the passes that ended at `passes` (ascending; a session's,
    /// a snapshot's) the prompt keeps, of the `limit` first positions it shares with them
    /// (`common` tokens in all): up to the last of those ends the state can go back to (`ok`)
    /// such that every pass up to it ended where the prompt's own passes end. The entries
    /// before it are then the ones a session that held nothing computes for this prompt.
    /// Every end is compared, not the last two: two prompts can share their tokens and be cut
    /// otherwise below (a snapshot of an engine with another chunk; a message whose text
    /// reads as the template's own turns).
    fn kept(
        &mut self,
        e: &Engine,
        ids: &[u32],
        passes: &[usize],
        known: &[(usize, u64)],
        (limit, common): (usize, usize),
        ok: &dyn Fn(usize) -> bool,
    ) -> usize {
        // (0: a prompt read whole, without a cut.)
        if passes.first().is_none_or(|&p| p == 0 || p > limit) {
            return 0;
        }
        let ends = self.ends_to(e, ids, limit, known, common);
        let mut at = 0;
        for (i, &p) in passes.iter().enumerate() {
            if p > limit || ends.get(i) != Some(&p) {
                break;
            }
            if ok(p) {
                at = p;
            }
        }
        at
    }

    /// The cuts from `skip` on, ascending: the turns that could cut the prompt after `skip`
    /// are rendered, the latest first, until one ends at or before it (or in the head).
    fn from(&mut self, e: &Engine, ids: &[u32], skip: usize) -> Vec<usize> {
        let floor = skip.max(self.shared);
        while self.lo < self.hi && (self.hi == self.turns.len() || self.at[self.hi].is_none_or(|a| a > floor)) {
            self.hi -= 1;
            self.render(e, ids, self.hi, &[], 0);
        }
        generate::prompt_cuts_min(self.shared, &self.turn_cuts(), skip, self.len, self.limit, self.min)
    }
}

/// Count without checking out a generation session. For a template that
/// renders one turn at a time, use the same renderer as Engine::render_prompt.
/// Counting media still needs a model-specific way to size the placeholders.
#[cfg(feature = "server")]
pub(crate) fn count_prompt(
    fmt: &dyn ChatFormat,
    tok: &Tokenizer,
    c: &ChatConfig,
    messages: &[Message],
    media: &mut dyn FnMut(&Attachments) -> Result<String>,
) -> Result<usize> {
    if let Some(ids) = conversation_ids_with(fmt, tok, c, messages, media)? {
        return Ok(ids.len());
    }
    let system = || crate::tools::default_system_prompt(!c.tools.is_empty());
    let prompt = render_turns(fmt, c, messages, &system, &mut |a| {
        if a.is_empty() { Ok(String::new()) } else { media(a) }
    })?;
    Ok(prompt.encode(tok)?.len())
}

/// The tokens of the prompt [`Engine::chat`] feeds for `messages` under the settings `c`,
/// without an engine: for the formats that render a conversation as a whole (None for the
/// others) and messages without attachments (an error with some: see
/// [`conversation_ids_with`]).
pub fn conversation_ids(fmt: &dyn ChatFormat, tok: &Tokenizer, c: &ChatConfig, messages: &[Message]) -> Result<Option<Vec<u32>>> {
    conversation_ids_with(fmt, tok, c, messages, &mut |_| {
        bail!("a conversation with attachments is counted by an engine")
    })
}

/// How many of the prompt's tokens `ids` every conversation with the system prompt and tools
/// of `messages` and `c` starts with (`default_system`: the default system prompt's text, asked
/// when it is the one in effect): the first cut of a prompt ([`crate::generate::prompt_cuts`]),
/// where the engine and the command line's own loops both end the first pass over a prompt
/// they feed to a session that keeps checkpoints. The head is tokenized as the conversation's
/// prompt is (the ids of a marked prompt are not those of its text).
pub fn shared_prefix_len(
    fmt: &dyn ChatFormat,
    tok: &Tokenizer,
    c: &ChatConfig,
    messages: &[Message],
    default_system: &dyn Fn() -> String,
    ids: &[u32],
) -> usize {
    let sys: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == Role::System)
        .map(|m| m.content.as_str())
        .collect();
    let system = if sys.is_empty() {
        match &c.system {
            SystemPrompt::Default => Some(default_system()),
            SystemPrompt::None => None,
            SystemPrompt::Text(t) => Some(t.clone()),
        }
    } else {
        Some(sys.join("\n\n"))
    };
    // (Tokenized as the conversation's prompt is: the ids of a marked prompt are not those
    // of its text.)
    let head = if fmt.conversation_prompt(&chat::Conversation::default()).is_some() {
        // The system messages where they stand, and an empty first message.
        let opens = |m: &Message| matches!(m.role, Role::System | Role::LatestReminder);
        let first = messages.iter().position(|m| !opens(m)).unwrap_or(messages.len());
        let own_reminder = messages.iter().any(|m| m.role == Role::LatestReminder);
        let mut turns: Vec<chat::Turn> = Vec::new();
        for (i, m) in messages.iter().enumerate() {
            if i == first {
                if !own_reminder {
                    turns.extend(c.latest_reminder.as_deref().map(chat::Turn::Reminder));
                }
                turns.push(chat::Turn::User(chat::Prompt::new()));
            } else if m.role == Role::System {
                turns.push(chat::Turn::System(&m.content));
            } else if m.role == Role::LatestReminder && i < first {
                turns.push(chat::Turn::Reminder(&m.content));
            }
        }
        let conv = c.conversation(if sys.is_empty() { system.as_deref() } else { None }, &turns);
        fmt.conversation_prompt(&conv).unwrap_or_default()
    } else {
        fmt.first_turn_prompt(system.as_deref(), c.think, &c.tools, &chat::Prompt::new())
    };
    let Ok(head) = head.encode(tok) else { return 0 };
    head.iter().zip(ids).take_while(|(a, b)| a == b).count()
}

/// [`conversation_ids`] for messages with attachments: `media` gives the placeholders of a
/// message's (as [`crate::mm`] writes them: for DeepSeek V4.1,
/// [`crate::mm::deepseek41_placeholders`], which follow from the sizes of the images). The ids
/// are those of the prompt; the embeddings the engine puts at the placeholders are not made.
pub fn conversation_ids_with(
    fmt: &dyn ChatFormat,
    tok: &Tokenizer,
    c: &ChatConfig,
    messages: &[Message],
    media: &mut dyn FnMut(&Attachments) -> Result<String>,
) -> Result<Option<Vec<u32>>> {
    if fmt.conversation_prompt(&chat::Conversation::default()).is_none() {
        return Ok(None);
    }
    let system = || crate::tools::default_system_prompt(!c.tools.is_empty());
    let prompt = render_conversation(fmt, c, messages, &system, &mut |a| match a.is_empty() {
        true => Ok(String::new()),
        false => media(a),
    })?;
    prompt.encode(tok).map(Some)
}

/// The generation prompt `fmt` writes after tool results (in thinking mode or not), for a
/// format whose results are a turn of their own that the generation prompt follows (ChatML's
/// user or tool turn of results, GLM's observation): what the results and a user turn both
/// end with, after the token that ends a turn. A user message right after the results
/// ([`Engine::render_prompt`]) takes its place. None for a format whose results stay in the
/// model's turn (Gemma 4) or end otherwise (Mistral's `[/TOOL_RESULTS]`, then no generation
/// prompt): the model's turn is closed there, as after a reply.
pub(crate) fn results_generation_prompt(fmt: &dyn ChatFormat, think: bool) -> Option<String> {
    if let Some(g) = fmt.results_reply_prompt(think) {
        return Some(g);
    }
    let user = fmt.user_turn("\u{1}", think);
    let results = fmt.tool_results(&[ToolResult::new("t", "\u{2}")], think);
    let n = user
        .chars()
        .rev()
        .zip(results.chars().rev())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a.len_utf8())
        .sum::<usize>();
    let common = &results[results.len() - n..];
    let end = fmt.end_of_model_turn();
    let g = if end.is_empty() {
        Some(common)
    } else {
        common.strip_prefix(end.as_str())
    }?;
    (!g.is_empty()).then(|| g.to_string())
}

/// Puts the generation prompt of thinking mode in place of the one without thinking that ends
/// `text` (for a past reply whose reasoning is written: [`ChatFormat::assistant_text_reasoned`] follows
/// the former); whether it could (`text` ends with the latter).
fn thinking_generation_prompt(fmt: &dyn ChatFormat, text: &mut chat::Prompt) -> bool {
    // (What the user turns' ends differ in, from where they part.)
    let (on, off) = (fmt.user_turn("\u{1}", true), fmt.user_turn("\u{1}", false));
    let (Some((_, on)), Some((_, off))) = (on.split_once('\u{1}'), off.split_once('\u{1}')) else {
        return false;
    };
    let common = on
        .chars()
        .zip(off.chars())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a.len_utf8())
        .sum::<usize>();
    // (From where they part, or earlier when that is inside a control token.)
    for k in (0..=common).rev().filter(|&k| on.is_char_boundary(k)) {
        if off[k..].is_empty() || text.strip_suffix(&off[k..]) {
            text.push_template(&on[k..]);
            return true;
        }
    }
    false
}

/// What tool results end with in thinking mode beyond what they end with otherwise, when they
/// end the same way but for it: what opens the reply's thinking (Gemma 4's
/// `<|channel>thought\n`, its template's generation prompt after results in thinking mode).
/// None when thinking is off or the format has no such opening.
pub(crate) fn results_thinking_open(fmt: &dyn ChatFormat, think: bool) -> Option<String> {
    if !think {
        return None;
    }
    let r = [ToolResult::new("t", "\u{2}")];
    let (on, off) = (fmt.tool_results(&r, true), fmt.tool_results(&r, false));
    on.strip_prefix(off.as_str())
        .filter(|o| !o.is_empty() && !off.is_empty())
        .map(str::to_string)
}

/// What a tool result that held only attachments says once `hoist_tool_media` moved them.
pub(crate) const TOOL_MEDIA_BELOW: &str = "(the result is attached below)";

/// For a chat format that takes attachments in user messages only (every format without
/// content blocks: all but DeepSeek V4.1's): moves the attachments of each tool result into a
/// user message placed after the round's results (`Attached media from the result of tool
/// NAME:`, one per result, in order), so that a tool that returns a picture (an agent's file
/// reader on an image) is read instead of refused. The result keeps its text (`(the result is
/// attached below)` when it had none). Returns whether anything moved.
pub fn hoist_tool_media(messages: &mut Vec<Message>) -> bool {
    if !messages.iter().any(|m| m.role == Role::Tool && !m.media.is_empty()) {
        return false;
    }
    let mut out = Vec::with_capacity(messages.len() + 1);
    let mut held: Vec<Message> = Vec::new();
    for mut m in std::mem::take(messages) {
        if m.role != Role::Tool {
            out.append(&mut held);
        } else if !m.media.is_empty() {
            let text = match m.name.as_deref() {
                Some(n) => format!("Attached media from the result of tool {n}:"),
                None => "Attached media from tool result:".to_string(),
            };
            held.push(Message::new(Role::User, text).with_media(std::mem::take(&mut m.media)));
            m.parts.clear();
            if m.content.trim().is_empty() {
                m.content = TOOL_MEDIA_BELOW.to_string();
            }
        }
        out.push(m);
    }
    out.append(&mut held);
    *messages = out;
    true
}

/// The content of user message `m` as a prompt, `media` being the placeholders of its
/// attachments as [`crate::mm`] writes them: [`ChatFormat::user_content`] (the attachments,
/// then the text), or for a format that keeps a message's blocks in order
/// ([`ChatFormat::content_blocks`]) and a message that has them, [`Message::parts`] in their
/// order.
pub(crate) fn user_content(fmt: &dyn ChatFormat, m: &Message, media: &str) -> Result<chat::Prompt> {
    let Some((sep, image)) = fmt.content_blocks().filter(|_| !m.parts.is_empty()) else {
        return Ok(fmt.user_content(media, &m.content));
    };
    let runs = chat::Prompt::image_runs(media, sep, image).with_context(|| format!("unexpected media placeholders {media:?}"))?;
    let blocks: Vec<Option<&str>> = m
        .parts
        .iter()
        .map(|p| match p {
            Part::Text(t) => Some(t.as_str()),
            Part::Image => None,
        })
        .collect();
    chat::Prompt::blocks(sep, image, &runs, &blocks).with_context(|| {
        let images = blocks.iter().filter(|b| b.is_none()).count();
        format!("a message has {images} image part(s) and {} image(s)", runs.len())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolCall;

    #[test]
    fn conversation_keys_match_earlier_cache_files() {
        use crate::snapshot::hash_fast;
        let mut messages = vec![
            Message::system("setup"),
            Message::user("English\0日本語"),
            Message::assistant("𝛑".repeat(1024)),
            Message::tool("time", "noon"),
            Message::latest_reminder(""),
        ];
        for len in 0..64 {
            messages.push(Message::user("a".repeat(len)));
        }
        for (system, base) in [
            (SystemPrompt::Default, "default\0"),
            (SystemPrompt::None, "none\0"),
            (SystemPrompt::Text("文".into()), "text\0文"),
        ] {
            let keys = ConversationDates::keys(&system, &messages);
            let mut h = hash_fast(base.as_bytes());
            for (m, key) in messages.iter().zip(keys) {
                h = hash_fast(format!("{h:016x}\0{}\0{}", m.role as u8, m.content).as_bytes());
                assert_eq!(key, h);
            }
        }
    }

    #[test]
    fn conversation_dates_evict_the_least_recent_key_across_rewrites() {
        let dir = crate::testdir::path("date-lru");
        std::fs::create_dir_all(&dir).unwrap();
        let mut d = ConversationDates::default();
        let cap = ConversationDates::KEPT as u64;
        for key in 0..cap {
            d.keep(key, key as i64);
        }
        d.touch(0);
        d.keep(1, 1);
        d.keep(2, 42);
        d.remove(3);
        d.keep(cap, 70);
        d.keep(cap + 1, 71);
        assert_eq!(d.kept.len(), d.order.len());
        assert_eq!(d.find(&[0, 3, 4]), Some(0));
        assert_eq!(d.find(&[2]), Some(42));
        d.open(&dir);
        d.rewrite();
        let mut restored = ConversationDates::default();
        restored.open(&dir);
        assert_eq!(restored.order.len(), cap as usize);
        restored.keep(cap + 2, 72);
        assert_eq!(restored.find(&[3, 4, 5]), None);
        assert_eq!(restored.find(&[0, 1, 2]), Some(42));
        assert_eq!(restored.find(&[cap, cap + 1]), Some(71));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prompt_cut_keys_stop_at_the_first_attachment() {
        let mut messages = vec![
            Message::user("a"),
            Message::assistant("b"),
            Message::user("c"),
            Message::assistant("d"),
            Message::user("e"),
        ];
        let keys = |messages: &[Message]| PromptCuts::new(0, 128, None, Some(messages), 64, Vec::new()).render_keys("config".into());
        let plain = keys(&messages);
        assert_eq!(plain.len(), 3);
        assert!(plain.iter().all(|&h| h != 0));
        messages[2].media.images.push("picture.png".into());
        assert_eq!(keys(&messages), [plain[0], 0, 0]);
        messages[0].parts.push(Part::Text("a".into()));
        assert_eq!(keys(&messages), [0, 0, 0]);
        assert_eq!(keys(&[]), [0]);
    }

    #[test]
    fn assistant_text_round_trips_tool_calls() {
        let mut args = serde_json::Map::new();
        args.insert("city".into(), "Paris".into());
        args.insert("days".into(), 3.into());
        let call = ToolCall {
            name: "weather".into(),
            arguments: args,
        };
        let minimax = chat::MiniMaxChat::for_template(None);
        let formats: [&dyn ChatFormat; 5] = [&chat::GemmaChat, &chat::QWEN, &chat::QWEN3, &chat::MistralChat, &minimax];
        for f in formats {
            let t = f.assistant_text("Let me check.", std::slice::from_ref(&call));
            assert_eq!(f.parse_tool_calls(&t), vec![call.clone()], "{t}");
        }
        let t = chat::DeepSeekChat.assistant_text("", std::slice::from_ref(&call));
        assert_eq!(chat::DeepSeekChat.parse_tool_calls(&t), vec![call]);
        assert_eq!(chat::QWEN.assistant_text("plain", &[]), "plain");
    }
}

#[cfg(all(test, has_test_data))]
mod nemotron_tests {
    use super::*;

    /// A conversation of `tests/data/nemotron_chat.json` as a request renders it.
    fn rendered(fmt: &dyn ChatFormat, case: &serde_json::Value) -> String {
        let c = ChatConfig {
            system: SystemPrompt::None,
            think: case["think"].as_bool().unwrap(),
            tools: serde_json::from_value(case["tools"].clone()).unwrap(),
            // (The templates' `truncate_history_thinking`, when the case sets it.)
            keep_reasoning: case["keep"] == true,
            drop_reasoning: case["keep"] == false,
            ..Default::default()
        };
        let messages: Vec<Message> = case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| Message::from_json(m).unwrap())
            .collect();
        render_conversation(fmt, &c, &messages, &|| unreachable!(), &mut |_| Ok(String::new()))
            .unwrap()
            .to_string()
    }

    /// The Nemotron-H formats render every conversation of the fixture as their release's
    /// `chat_template.jinja` does (`tools/ref_nemotron_chat.py`: jinja2 as transformers sets it
    /// up), and a template is recognized by the lines that tell the releases apart.
    #[test]
    fn nemotron_conversations_match_the_templates() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../tests/data/nemotron_chat.json")).unwrap();
        let formats = [
            ("v35", &chat::NEMOTRON_V35),
            ("nano3", &chat::NEMOTRON_NANO3),
            ("cascade2", &chat::NEMOTRON_CASCADE2),
            ("cascade3", &chat::NEMOTRON_CASCADE3),
        ];
        for (name, fmt) in formats {
            let release = &fixture[name];
            assert!(
                std::ptr::eq(chat::NemotronChat::for_template(release["digest"].as_str()), fmt),
                "{name}: its template gives another format"
            );
            let cases = release["cases"].as_array().unwrap();
            assert_eq!(cases.len(), 42, "{name}");
            for case in cases {
                let what = format!("{name}, {}", case["name"]);
                assert_eq!(rendered(fmt, case), case["text"].as_str().unwrap(), "{what}");
            }
        }
        assert!(std::ptr::eq(chat::NemotronChat::for_template(None), &chat::NEMOTRON_V35));
    }
}

#[cfg(test)]
mod hoist_tests {
    use super::*;

    /// A round's tool results keep together; each result's attachments follow in a user
    /// message, in order; conversations without them are left as they are.
    #[test]
    fn tool_media_moves_after_the_round() {
        let media = |name: &str| {
            let mut a = Attachments::default();
            a.images.push(name.into());
            a
        };
        let mut plain = vec![Message::user("a"), Message::tool("read", "text")];
        assert!(!hoist_tool_media(&mut plain));
        assert_eq!(plain.len(), 2);

        let mut first = Message::tool("read", "").with_media(media("a.png"));
        first.parts = vec![Part::Image];
        let mut unnamed = Message::tool("x", "seen").with_media(media("b.png"));
        unnamed.name = None;
        let mut m = vec![
            Message::user("look").with_media(media("u.png")),
            Message::assistant(""),
            first,
            Message::tool("grep", "lines"),
            unnamed,
            Message::assistant("done"),
        ];
        assert!(hoist_tool_media(&mut m));
        let shape: Vec<(Role, &str, usize)> = m.iter().map(|x| (x.role, x.content.as_str(), x.media.images.len())).collect();
        assert_eq!(
            shape,
            vec![
                (Role::User, "look", 1),
                (Role::Assistant, "", 0),
                (Role::Tool, TOOL_MEDIA_BELOW, 0),
                (Role::Tool, "lines", 0),
                (Role::Tool, "seen", 0),
                (Role::User, "Attached media from the result of tool read:", 1),
                (Role::User, "Attached media from tool result:", 1),
                (Role::Assistant, "done", 0),
            ]
        );
        assert!(m[2].parts.is_empty());
        assert_eq!(m[5].media.images[0].to_str(), Some("a.png"));
        // A conversation that ends on the results: the pictures after them.
        let mut m = vec![
            Message::user("look"),
            Message::assistant(""),
            Message::tool("read", "ok").with_media(media("a.png")),
        ];
        assert!(hoist_tool_media(&mut m));
        assert_eq!(
            m.iter().map(|x| x.role).collect::<Vec<_>>(),
            [Role::User, Role::Assistant, Role::Tool, Role::User]
        );
    }
}

/// The differential check of the chat formats against the models' own chat templates
/// (`tools/chat_template_diff.py`, which runs this): renders the conversations of
/// `$OXINFER_TEMPLATE_CASES` (JSON written by the script) in each format and writes the prompts
/// as JSON to `$OXINFER_TEMPLATE_OUT`. A format whose checkpoint picks it from its template reads
/// it from `$OXINFER_TEMPLATE_DIRS/<name>/` (the downloaded `tokenizer_config.json` /
/// `chat_template.jinja`). An image is written as `crate::mm` writes it for the vision formats
/// the script compares it for (`image_markup`), `<IMAGE>` for the others; the prompts are dated
/// 2026-01-01.
#[cfg(test)]
mod template_dump {
    use super::*;
    use crate::tools::ToolCall;
    use serde_json::Value;

    fn format(name: &str, dir: &std::path::Path) -> Option<&'static (dyn ChatFormat + Sync)> {
        let d = dir.join(name);
        Some(match name {
            "gemma4" | "gemma4_26b" | "gemma4_31b" => chat::GemmaChat::for_model(&d),
            "gemma3" => &chat::Gemma3Chat,
            "qwen35"
            | "qwen38"
            | "qwen36moe"
            | "qwen3"
            | "qwen3pocket"
            | "qwen4"
            | "qwen38next"
            | "qwen3moe"
            | "qwen3moe_instruct2507"
            | "qwen3moe_thinking2507"
            | "qwen3coder" => chat::QwenChat::for_model(&d),
            "qwen25vl" | "qwen25" => Box::leak(Box::new(chat::Qwen2Chat::for_model(&d))),
            "lfm3" => &chat::Lfm3Chat,
            "llama3" | "llama32_3b" | "llama31" | "llama33" => chat::Llama3Chat::for_model(&d),
            "granite" => &chat::GraniteChat,
            "mistral_large4" => &chat::MistralChat,
            "deepseek41" => &chat::DeepSeek41Chat,
            "minimax_m2" | "minimax_m3" | "minimax_m31" | "minimax01" | "minimax_m1" => chat::minimax_for_model(&d),
            "glm53" | "glm54" => &chat::GlmChat,
            "nemotron35" | "cascade3" => chat::NemotronChat::for_model(&d),
            "inkling" => &chat::InklingChat,
            "glimmer" => &chat::GlimmerChat,
            "raon" => &chat::RaonChat,
            "ripple" => &chat::RippleChat,
            "minicpm" => &chat::MiniCpmChat,
            "ergo" => &crate::ergo_chat::ErgoChat,
            "longcat" | "longcat_lite" => crate::longcat_chat::LongcatChat::for_model(&d).ok()?,
            _ => return None,
        })
    }

    fn message(m: &Value) -> Message {
        let s = |k: &str| m[k].as_str().unwrap_or_default().to_string();
        let role = match m["role"].as_str() {
            Some("system") => Role::System,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            _ => Role::User,
        };
        let mut msg = Message::new(role, s("content"));
        if let Some(r) = m["reasoning"].as_str() {
            msg.reasoning = Some(r.to_string());
        }
        if let Some(calls) = m["tool_calls"].as_array() {
            msg.tool_calls = calls
                .iter()
                .map(|c| ToolCall::new(c["name"].as_str().unwrap(), c["arguments"].as_object().cloned().unwrap_or_default()))
                .collect();
        }
        if role == Role::Tool {
            msg.name = m["name"].as_str().map(str::to_string);
        }
        for i in 0..m["image"].as_u64().unwrap_or(0) {
            msg.media.images.push(format!("image{i}.png").into());
        }
        msg
    }

    /// The prompt of `messages` in `fmt` (thinking or not, the tools declared, no system prompt
    /// but the messages'), or the error; an image is `<IMAGE>`, the date 2026-01-01.
    pub(super) fn prompt(fmt: &dyn ChatFormat, think: bool, tools: &[ToolSpec], messages: &[Message]) -> Result<String> {
        prompt_with(fmt, think, tools, messages, "<IMAGE>")
    }

    /// The soft tokens of an image in [`image_markup`].
    const IMAGE_TOKENS: usize = 3;

    /// The text `crate::mm` writes for an image of [`IMAGE_TOKENS`] soft tokens in the format
    /// `name`, for the formats the script compares it for (with the template's own markup as
    /// the model's processor expands it); `<IMAGE>` for the others.
    fn image_markup(name: &str) -> String {
        let n = IMAGE_TOKENS;
        match name {
            "qwen35" | "qwen36moe" | "qwen38" | "qwen38next" | "qwen4" | "qwen25vl" => {
                let [start, pad, end] = crate::qwen_vision::QWEN_MARKERS;
                format!("{start}{}{end}", pad.repeat(n))
            }
            "gemma4" | "gemma4_26b" | "gemma4_31b" => format!("<|image>{}<image|>", "<|image|>".repeat(n)),
            "gemma3" => format!("<start_of_image>{}<end_of_image>", "<image_soft_token>".repeat(n)),
            "glm54" => format!("<|begin_of_image|>{}<|end_of_image|>", "<|image|>".repeat(n)),
            _ => "<IMAGE>".to_string(),
        }
    }

    /// [`prompt`] with an image written `image`.
    fn prompt_with(fmt: &dyn ChatFormat, think: bool, tools: &[ToolSpec], messages: &[Message], image: &str) -> Result<String> {
        // (The script's templates are dated 2026-01-01.)
        let _date = crate::clock::prompt_dated(1_767_225_600);
        let mut c = ChatConfig {
            think,
            tools: tools.to_vec(),
            ..ChatConfig::default()
        };
        c.system = SystemPrompt::None;
        let mut media = |a: &Attachments| Ok(image.repeat(a.images.len()));
        let none = || String::new();
        let p = if fmt.conversation_prompt(&chat::Conversation::default()).is_some() {
            render_conversation(fmt, &c, messages, &none, &mut media)
        } else {
            render_turns(fmt, &c, messages, &none, &mut media)
        }?;
        Ok(p.to_string())
    }

    /// The prompt of one case in `fmt`, or the error.
    fn render(fmt: &dyn ChatFormat, case: &Value, image: &str) -> String {
        let tools: Vec<ToolSpec> = case["tools"]
            .as_array()
            .map(|t| t.iter().map(|t| serde_json::from_value(t.clone()).unwrap()).collect())
            .unwrap_or_default();
        let messages: Vec<Message> = case["messages"].as_array().unwrap().iter().map(message).collect();
        match prompt_with(fmt, case["think"].as_bool().unwrap_or(false), &tools, &messages, image) {
            Ok(p) => p,
            Err(e) => format!("ERROR: {e:#}"),
        }
    }

    #[test]
    #[ignore = "run by tools/chat_template_diff.py"]
    fn dump_chat_templates() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"));
        let cases: Value = serde_json::from_slice(&std::fs::read(var("OXINFER_TEMPLATE_CASES")).unwrap()).unwrap();
        let dirs = std::path::PathBuf::from(var("OXINFER_TEMPLATE_DIRS"));
        let mut out = serde_json::Map::new();
        for name in cases["formats"].as_array().unwrap().iter().filter_map(Value::as_str) {
            let Some(fmt) = format(name, &dirs) else { continue };
            let mut rendered = serde_json::Map::new();
            for case in cases["cases"].as_array().unwrap() {
                rendered.insert(
                    case["name"].as_str().unwrap().to_string(),
                    render(fmt, case, &image_markup(name)).into(),
                );
            }
            out.insert(name.to_string(), rendered.into());
        }
        std::fs::write(var("OXINFER_TEMPLATE_OUT"), serde_json::to_vec_pretty(&Value::Object(out)).unwrap()).unwrap();
    }
}

/// The chat formats' renderings of the conversations where they differed from the models' own
/// templates (`tools/chat_template_diff.py`), as the templates render them.
#[cfg(test)]
mod template_match {
    use super::template_dump::prompt;
    use super::*;
    use crate::tools::ToolCall;

    fn weather() -> Vec<ToolSpec> {
        vec![ToolSpec::new(
            "get_weather",
            "Get the current weather in a city.",
            serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
        )]
    }

    fn call() -> ToolCall {
        let mut args = serde_json::Map::new();
        args.insert("city".into(), "Paris".into());
        ToolCall::new("get_weather", args)
    }

    /// A call, its result, then a user message (`results_then_user`).
    fn results_then_user() -> Vec<Message> {
        vec![
            Message::user("Q"),
            Message::assistant("").with_tool_calls(vec![call()]),
            Message::tool("get_weather", "Sunny"),
            Message::user("U"),
        ]
    }

    /// Gemma 4 in thinking mode: what follows tool results when no reply is generated there (a
    /// user message, a past reply) takes back the thought channel their generation prompt
    /// opened, as its template writes them. Before: `<tool_response|><|channel>thought\n<turn|>`,
    /// and a past answer after the results read as its thinking.
    #[test]
    fn gemma4_after_results_in_thinking_mode() {
        let response = "<|tool_response>response:get_weather{value:<|\"|>Sunny<|\"|>}<tool_response|>";
        for fmt in [&chat::GemmaChat as &dyn ChatFormat, &chat::GemmaChatLarge] {
            let p = prompt(fmt, true, &weather(), &results_then_user()).unwrap();
            let tail = format!("{response}<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\n");
            assert!(p.ends_with(&tail), "{p}");
            let mut m = results_then_user();
            m.insert(3, Message::assistant("It is sunny."));
            let p = prompt(fmt, true, &weather(), &m).unwrap();
            let tail = format!("{response}It is sunny.<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\n");
            assert!(p.ends_with(&tail), "{p}");
            // The generation prompt after results opens it still.
            let p = prompt(fmt, true, &weather(), &m[..3]).unwrap();
            assert!(p.ends_with(&format!("{response}<|channel>thought\n")), "{p}");
        }
    }

    /// Llama 3.1 / 3.2 / 3.3: the tools at the start of the first user message, a call as bare
    /// JSON, its result an `ipython` turn of a JSON string, as their template writes them
    /// (`tools/chat_template_diff.py`: the same for every case but two calls in one reply, which
    /// the template refuses). Before: the tools were left out and a call was refused.
    #[test]
    fn llama3_tools_as_the_template() {
        let want = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython\nCutting Knowledge Date: December 2023\nToday Date: 01 Jan 2026\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nGiven the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n{\n    \"type\": \"function\",\n    \"function\": {\n        \"name\": \"get_weather\",\n        \"description\": \"Get the current weather in a city.\",\n        \"parameters\": {\n            \"type\": \"object\",\n            \"properties\": {\n                \"city\": {\n                    \"type\": \"string\"\n                }\n            },\n            \"required\": [\n                \"city\"\n            ]\n        }\n    }\n}\n\nQ<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}<|eot_id|><|start_header_id|>ipython<|end_header_id|>\n\n\"Sunny\"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nU<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
        assert_eq!(
            prompt(&chat::Llama3Chat::TODAY, false, &weather(), &results_then_user()).unwrap(),
            want
        );
        // The reply's text before its call is left out, as the template does; the generation
        // prompt after the results is the template's.
        let mut m = results_then_user();
        m[1].content = "Let me check.".into();
        m.pop();
        let p = prompt(&chat::Llama3Chat::TODAY, false, &weather(), &m).unwrap();
        let cut = want.find("<|start_header_id|>user<|end_header_id|>\n\nU").unwrap();
        assert_eq!(p, format!("{}<|start_header_id|>assistant<|end_header_id|>\n\n", &want[..cut]));
        // Without tools: no `Environment: ipython`, the user message alone.
        let p = prompt(&chat::Llama3Chat::TODAY, false, &[], &[Message::user(" Q\n")]).unwrap();
        assert_eq!(
            p,
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 01 Jan 2026\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nQ<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    /// Llama 3.1 / 3.2 / 3.3: two calls in one reply (which the model writes apart by `; `)
    /// are written as the template writes the two replies of one call each it takes for them
    /// (it raises on a reply with two, "This model only supports single tool-calls at once!"),
    /// then the two results. Before: `{...}; {...}` in one reply, which no template renders.
    #[test]
    fn llama3_two_calls_as_two_replies() {
        let mut time = serde_json::Map::new();
        time.insert("city".into(), "Tokyo".into());
        let time = ToolCall::new("get_time", time);
        let raw = r#"{"name": "get_weather", "parameters": {"city": "Paris"}}; {"name": "get_time", "parameters": {"city": "Tokyo"}}"#;
        let fmt = &chat::Llama3Chat::TODAY;
        assert_eq!(fmt.parse_tool_calls(raw), vec![call(), time.clone()]);
        let m = vec![
            Message::user("Q"),
            Message::assistant("").with_tool_calls(vec![call(), time]),
            Message::tool("get_weather", "Sunny"),
            Message::tool("get_time", "09:00"),
        ];
        let p = prompt(fmt, false, &weather(), &m).unwrap();
        let tail = "Q<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"get_time\", \"parameters\": {\"city\": \"Tokyo\"}}<|eot_id|><|start_header_id|>ipython<|end_header_id|>\n\n\"Sunny\"<|eot_id|><|start_header_id|>ipython<|end_header_id|>\n\n\"09:00\"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
        assert!(p.ends_with(tail), "{p}");
    }

    /// Llama 3's date when the request gives none, its template's default `date_string`: 3.1's
    /// and 3.3's `26 Jul 2024`, 3.2's `strftime_now` (today: the conversation's date), today
    /// without a template. Before: today's for all three.
    #[test]
    fn llama3_dates_as_the_template() {
        let llama31 = "{%- if not date_string is defined %}\n    {%- set date_string = \"26 Jul 2024\" %}\n{%- endif %}<|start_header_id|>";
        let llama32 = "{%- if not date_string is defined %}\n    {%- if strftime_now is defined %}\n        {%- set date_string = strftime_now(\"%d %b %Y\") %}\n    {%- else %}\n        {%- set date_string = \"26 Jul 2024\" %}\n    {%- endif %}\n{%- endif %}<|start_header_id|>";
        let other = "{%- set date_string = \"01 Apr 2025\" %}<|start_header_id|>";
        for (template, date) in [
            (Some(llama31), "26 Jul 2024"),
            (Some(llama32), "01 Jan 2026"),
            (None, "01 Jan 2026"),
            (Some("<|start_header_id|>"), "01 Jan 2026"),
            (Some(other), "01 Apr 2025"),
        ] {
            let fmt = chat::Llama3Chat::for_template(template);
            let p = prompt(fmt, false, &[], &[Message::user("Q")]).unwrap();
            assert!(p.contains(&format!("\nToday Date: {date}\n\n<|eot_id|>")), "{template:?}: {p}");
        }
    }

    /// MiniMax-M1: each result a `tool` turn of its own, as its template writes a `tool` message
    /// each. Before: the results of a round in one turn.
    #[test]
    fn minimax_m1_a_turn_a_result() {
        let fmt = chat::MiniMax01Chat::for_template("{{ '<begin_of_document>' }}<beginning_of_sentence>");
        let results = [ToolResult::new("get_weather", "Sunny"), ToolResult::new("get_time", "09:00")];
        assert_eq!(
            fmt.tool_results(&results, false),
            "<end_of_sentence>\n<beginning_of_sentence>tool name=tools\ntool name: get_weather\ntool result: Sunny\n\n<end_of_sentence>\n<beginning_of_sentence>tool name=tools\ntool name: get_time\ntool result: 09:00\n\n<end_of_sentence>\n<beginning_of_sentence>ai name=assistant\n"
        );
    }

    /// A call with its reasoning (sent back by the client), its result.
    fn reasoned_call() -> Vec<Message> {
        vec![
            Message::user("Q"),
            Message::assistant("").with_reasoning("R").with_tool_calls(vec![call()]),
            Message::tool("get_weather", "Sunny"),
        ]
    }

    /// Qwen3.5 / 3.6: a reply of the current tool loop keeps its reasoning, as the template
    /// writes it (`<think>\nR\n</think>\n\n`, thinking or not); before the last user message
    /// it is left out. Before: an empty block, `<think>\n\n</think>\n\n`, in the tool loop.
    #[test]
    fn qwen35_keeps_the_tool_loops_reasoning() {
        let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let results = "<|im_end|>\n<|im_start|>user\n<tool_response>\nSunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n";
        for (think, generation) in [(true, "<think>\n"), (false, "<think>\n\n</think>\n\n")] {
            let p = prompt(&chat::QWEN, think, &weather(), &reasoned_call()).unwrap();
            let tail = format!("<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\nR\n</think>\n\n{call}{results}{generation}");
            assert!(p.ends_with(&tail), "think {think}: {p}");
            // A user message later: the reply is before it, its reasoning left out.
            let mut m = reasoned_call();
            m.push(Message::user("U"));
            let p = prompt(&chat::QWEN, think, &weather(), &m).unwrap();
            assert!(!p.contains("\nR\n"), "think {think}: {p}");
        }
        // Qwen3.8 (`preserve_thinking`) keeps it before the last user message too, Qwen4 too.
        let mut m = reasoned_call();
        m.push(Message::user("U"));
        let p = prompt(&chat::QWEN_EFFORT, false, &weather(), &m).unwrap();
        assert!(
            p.contains(&format!("<|im_start|>assistant\n<think>\nR\n</think>\n\n{call}<|im_end|>")),
            "{p}"
        );
        let p = prompt(&chat::QWEN4, true, &weather(), &m).unwrap();
        assert!(p.contains("<|im_start|>assistant\n<think>R</think><tool_call>"), "{p}");
        let p = prompt(&chat::QWEN4, false, &weather(), &m).unwrap();
        assert!(p.contains("<|im_start|>assistant\n<think>R</think><tool_call>"), "{p}");
    }

    /// Qwen3: a reply's text and its first call are a line apart, as in its template
    /// (`(loop.first and content)`: `'\n'`). Before: a blank line.
    #[test]
    fn qwen3_text_then_call() {
        let m = [
            Message::user("Q"),
            Message::assistant("Let me check.").with_tool_calls(vec![call()]),
            Message::tool("get_weather", "Sunny"),
        ];
        for fmt in [&chat::QWEN3, &chat::QWEN3_PLAIN] {
            let p = prompt(fmt, true, &weather(), &m).unwrap();
            let want = "<|im_start|>assistant\nLet me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call><|im_end|>";
            assert!(p.contains(want), "{p}");
        }
    }

    /// The prompt of [`reasoned_call`] in `fmt`, thinking and not, and of it with a user message
    /// after it (thinking).
    fn reasoned(fmt: &dyn ChatFormat) -> [String; 3] {
        let mut later = reasoned_call();
        later.push(Message::user("U"));
        [
            prompt(fmt, true, &weather(), &reasoned_call()).unwrap(),
            prompt(fmt, false, &weather(), &reasoned_call()).unwrap(),
            prompt(fmt, true, &weather(), &later).unwrap(),
        ]
    }

    /// LFM3: a reply of the current tool loop keeps its reasoning, `<think>R</think>`, thinking
    /// or not; before the last user message the template's empty block. Before: `<think></think>`.
    #[test]
    fn lfm3_keeps_the_tool_loops_reasoning() {
        let reply = "<|im_start|>assistant\n<think>R</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>";
        let [on, off, later] = reasoned(&chat::Lfm3Chat);
        assert!(on.contains(reply), "{on}");
        assert!(off.contains(reply), "{off}");
        assert!(later.contains("<|im_start|>assistant\n<think></think><tool_call>"), "{later}");
    }

    /// Granite 4: a reply of the current tool loop keeps its reasoning,
    /// `<think>\nR\n</think>\n<tool_call>...`, thinking or not. Before: an empty block.
    #[test]
    fn granite_keeps_the_tool_loops_reasoning() {
        let reply = "<|im_start|>assistant\n<think>\nR\n</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<|im_end|>";
        let [on, off, later] = reasoned(&chat::GraniteChat);
        assert!(on.contains(reply), "{on}");
        assert!(off.contains(reply), "{off}");
        assert!(!later.contains("\nR\n"), "{later}");
        // With text: the text after the block, the calls after it.
        let mut m = reasoned_call();
        m[1].content = "Let me check.".into();
        let p = prompt(&chat::GraniteChat, true, &weather(), &m).unwrap();
        assert!(p.contains("<think>\nR\n</think>\nLet me check.\n<tool_call>"), "{p}");
    }

    /// MiniMax M2: a reply of the current tool loop keeps its reasoning,
    /// `<think>\nR\n</think>\n\n`, then its calls. Before: an empty block.
    #[test]
    fn minimax2_keeps_the_tool_loops_reasoning() {
        let fmt = chat::MiniMaxChat::for_template(None);
        let reply = "]~b]ai\n<think>\nR\n</think>\n\n\n<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Paris</parameter>\n</invoke>\n</minimax:tool_call>[e~[";
        let [on, off, later] = reasoned(&fmt);
        assert!(on.contains(reply), "{on}");
        assert!(off.contains(reply), "{off}");
        assert!(!later.contains("\nR\n"), "{later}");
    }

    /// MiniMax M3: its template's system turn ends with the thinking instructions; M3.1's adds
    /// the model's id. Before: the id for both.
    #[test]
    fn minimax3_model_id() {
        let m3 = chat::MiniMax3Chat::for_template("{%- if thinking_mode is defined -%} <mm:think>");
        let p = prompt(&m3, false, &[], &[Message::user("Hi")]).unwrap();
        assert!(
            p.contains(
                "Do not output any thinking process.\n</thinking_instructions>[e~[\n]~b]developer\nYou are a helpful assistant.[e~[\n"
            ),
            "{p}"
        );
        let m31 = chat::MiniMax3Chat::for_template("<mm:think> {{- '\\n\\n<model_id>8bb8149fe</model_id>' }}");
        let p = prompt(&m31, true, &[], &[Message::user("Hi")]).unwrap();
        assert!(
            p.contains("</thinking_instructions>\n\n<model_id>8bb8149fe</model_id>[e~[\n]~b]developer\n"),
            "{p}"
        );
    }

    /// MiniMax M3 / M3.1: every past reply keeps its reasoning,
    /// `<mm:think>R</mm:think>`, and with M3.1's adaptive thinking one without reasoning opens
    /// with `</mm:think>`, as their templates write them. Before: the reasoning left out, and
    /// M3.1's reply without `</mm:think>`.
    #[test]
    fn minimax3_past_replies() {
        let calls = "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>Paris]<]minimax[>[</city>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";
        let m3 = chat::MiniMax3Chat::for_template("{%- if thinking_mode is defined -%} <mm:think>");
        let m31 = chat::MiniMax3Chat::for_template("<mm:think> <model_id>");
        for fmt in [&m3, &m31] {
            let [on, off, later] = reasoned(fmt);
            let reply = format!("]~b]ai\n<mm:think>R</mm:think>{calls}[e~[");
            assert!(on.contains(&reply), "{on}");
            assert!(off.contains(&reply), "{off}");
            assert!(later.contains(&reply), "{later}");
        }
        let m = [Message::user("Hi"), Message::assistant("Hello!"), Message::user("U")];
        let p = prompt(&m31, true, &[], &m).unwrap();
        assert!(p.contains("]~b]ai\n</mm:think>Hello![e~[\n]~b]user\nU"), "{p}");
    }

    /// GLM-5.3: every past reply keeps its reasoning, `<think>R</think>`, thinking or not.
    /// Before: `<think></think>`.
    #[test]
    fn glm_keeps_the_reasoning() {
        let reply = "<|assistant|><think>R</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>";
        let [on, off, later] = reasoned(&chat::GlmChat);
        for p in [on, off, later] {
            assert!(p.contains(reply), "{p}");
        }
    }

    /// Raon: every past reply keeps its reasoning, `<think>\nR\n</think>\n\n`, thinking or
    /// not. Before: an empty block.
    #[test]
    fn raon_keeps_the_reasoning() {
        let reply = "<|im_start|>assistant\n<think>\nR\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let [on, off, later] = reasoned(&chat::RaonChat);
        for p in [on, off, later] {
            assert!(p.contains(reply), "{p}");
        }
    }

    /// Ripple: every past reply keeps its reasoning, `<think>\nR\n</think>\n` before its text,
    /// its calls each after a newline. Before: the reasoning left out.
    #[test]
    fn ripple_keeps_the_reasoning() {
        let reply = "<|im_start|>assistant\n<think>\nR\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call><|im_end|>";
        let [on, off, later] = reasoned(&chat::RippleChat);
        for p in [on, off, later] {
            assert!(p.contains(reply), "{p}");
        }
    }

    /// MiniCPM5: every past reply keeps its reasoning, `<think>\nR\n</think>\n\n`. Before: an
    /// empty block.
    #[test]
    fn minicpm_keeps_the_reasoning() {
        let reply = "<|im_start|>assistant\n<think>\nR\n</think>\n\n<function name=\"get_weather\"><param name=\"city\">Paris</param></function><|im_end|>";
        let [on, off, later] = reasoned(&chat::MiniCpmChat);
        for p in [on, off, later] {
            assert!(p.contains(reply), "{p}");
        }
    }

    /// Ergo: every past reply keeps its reasoning, `<ctrl1>R<ctrl2>`. Before: `<ctrl1><ctrl2>`.
    #[test]
    fn ergo_keeps_the_reasoning() {
        let reply = "Assistant<ctrl0><ctrl1>R<ctrl2><ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}<ctrl4>";
        let [on, off, later] = reasoned(&crate::ergo_chat::ErgoChat);
        for p in [on, off, later] {
            assert!(p.contains(reply), "{p}");
        }
    }

    /// Gemma 4: a reply of the current tool loop keeps its reasoning as a thought channel,
    /// thinking or not (the 12B / 31B / 26B-A4B format's empty channel of the generation
    /// prompt without thinking gives way to it). Before: the reasoning left out.
    #[test]
    fn gemma4_keeps_the_tool_loops_reasoning() {
        let reply = "<|turn>user\nQ<turn|>\n<|turn>model\n<|channel>thought\nR\n<channel|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|><|tool_response>";
        for fmt in [&chat::GemmaChat as &dyn ChatFormat, &chat::GemmaChatLarge] {
            let [on, off, later] = reasoned(fmt);
            assert!(on.contains(reply), "{on}");
            assert!(off.contains(reply), "{off}");
            assert!(!later.contains("\nR\n"), "{later}");
        }
    }

    /// Mistral Large 4: every past reply keeps its reasoning, `[THINK]R[/THINK]`, thinking or
    /// not. Before: the reasoning left out.
    #[test]
    fn mistral_keeps_the_reasoning() {
        let reply = "[INST]Q[/INST][THINK]R[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>";
        let [on, off, later] = reasoned(&chat::MistralChat);
        for p in [on, off, later] {
            assert!(p.contains(reply), "{p}");
        }
    }

    /// Inkling-2: a user message right after tool results follows them as it is (before: the
    /// end-of-turn token `<|content_model_end_sampling|>` between them), and every past reply
    /// keeps its reasoning as a thinking message (before: left out).
    #[test]
    fn inkling_results_then_user_and_reasoning() {
        for think in [false, true] {
            let p = prompt(&chat::InklingChat, think, &weather(), &results_then_user()).unwrap();
            let tail = "<|message_tool|>get_weather<|content_text|>Sunny<|end_message|><|message_user|><|content_text|>U<|end_message|>";
            assert!(p.ends_with(tail), "think {think}: {p}");
        }
        let reply = "<|message_model|><|content_thinking|>R<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|><|content_model_end_sampling|>";
        let [on, off, later] = reasoned(&chat::InklingChat);
        for p in [on, off, later] {
            assert!(p.contains(reply), "{p}");
        }
    }

    /// Muse Glimmer: a system message that opens the conversation is the instructions of the
    /// system part, as in its template. Before: a system message of its own after it.
    #[test]
    fn glimmer_system_message() {
        let m = [Message::system("Be brief."), Message::user("Hi")];
        let p = prompt(&chat::GlimmerChat, false, &[], &m).unwrap();
        assert!(
            p.contains("Current date: 2026-01-01.\n\nBe brief.\n\nReasoning strength: 8.\n\n"),
            "{p}"
        );
        assert_eq!(p.matches("<|start|>system").count(), 1, "{p}");
    }

    /// LongCat-2.5: a user message right after tool results takes the place of the generation
    /// prompt their turn ends with (before: the prompt stayed, then `</longcat_s>` closed an
    /// empty reply), and in thinking mode every past reply keeps its reasoning.
    #[test]
    fn longcat_results_then_user_and_reasoning() {
        let fmt = &crate::longcat_chat::LONGCAT;
        for (think, mark) in [
            (false, " /think_off <longcat_assistant><longcat_think>\n\n</longcat_think>\n"),
            (true, " /think_on <longcat_assistant><longcat_think>"),
        ] {
            let p = prompt(fmt, think, &weather(), &results_then_user()).unwrap();
            let tail = format!("<longcat_tool_response>get_weather\nSunny</longcat_tool_response><longcat_user>U{mark}");
            assert!(p.ends_with(&tail), "think {think}: {p}");
        }
        let [on, off, later] = reasoned(fmt);
        assert!(
            on.contains(
                "<longcat_user>Q /think_on <longcat_assistant><longcat_think>\nR\n</longcat_think>\n<longcat_tool_call>get_weather\n"
            ),
            "{on}"
        );
        assert!(!off.contains("\nR\n"), "{off}");
        assert!(later.contains("<longcat_think>\nR\n</longcat_think>\n"), "{later}");
    }

    /// Qwen2.5: tools declared after the system prompt, calls and results as its template
    /// writes them. Before: the tools were dropped without a word, and a conversation with
    /// calls was refused.
    #[test]
    fn qwen25_tools() {
        let template = r#"{%- if tools %}{{- '<|im_start|>system\n' }}{{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}<tools>{%- else %}{{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}{%- endif %}"#;
        let fmt = chat::Qwen2Chat::for_template(template);
        let m = [
            Message::user("Q"),
            Message::assistant("Let me check.").with_tool_calls(vec![call()]),
            Message::tool("get_weather", "Sunny"),
        ];
        let p = prompt(&fmt, false, &weather(), &m).unwrap();
        let want = concat!(
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.\n\n# Tools\n\n",
            "You may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the current weather in a city.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\n",
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n",
            "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\nLet me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call><|im_end|>\n",
            "<|im_start|>user\n<tool_response>\nSunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(p, want);
        // Qwen2.5-VL's template declares none.
        assert!(!chat::Qwen2Chat::for_template("<|im_start|>system").tools);
    }

    /// Mistral Large 4: a user message right after tool results follows `[/TOOL_RESULTS]` at
    /// once, as in its template. Before: `[/TOOL_RESULTS]</s>[INST]`, the `</s>` that ends a
    /// reply where none was. A call's arguments are JSON as the template's `tojson` writes it
    /// (before: `{"city":"Paris"}`).
    #[test]
    fn mistral_user_after_results() {
        for think in [false, true] {
            let p = prompt(&chat::MistralChat, think, &weather(), &results_then_user()).unwrap();
            let tail =
                "[INST]Q[/INST][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>[TOOL_RESULTS]Sunny[/TOOL_RESULTS][INST]U[/INST]";
            assert!(p.ends_with(tail), "think {think}: {p}");
        }
    }
}
