// Chat sessions behind one interface, so that the same conversation view drives the wasm engine
// in this tab or a model of the native backend:
//
//   session.send(text, settings, hooks) -> { promptTokens, prefill, tokens, decode, stopped }
//   session.stop()     ends the reply being written
//   session.reset()    starts a new conversation
//
// settings: { images: [{ url, kind: 'image' | 'audio' | 'video' | 'text', name }], system, think,
//             maxTokens, temperature, topP, noRepeatNgram, tools, toolChoice, task, reminder }
// hooks:    { onText(text, thinking), onTool(call) -> Promise<result text>, onNextReply(),
//             onStage(text) }
import { TOOL_SPECS, runTool } from './tools.js';

const MAX_TOOL_ROUNDS = 5;
const pause = () => new Promise((r) => setTimeout(r, 0));

/// The engine of this tab (lib/oxinfer.js), whose conversation state lives in the module.
export class WasmChat {
  constructor(engine) {
    this.engine = engine;
    this.stopRequested = false;
    this.toolsOn = null;
    this.supports = { images: false, tools: true, think: true, stages: false };
  }

  setTools(on) {
    if (this.toolsOn === on) return;
    this.toolsOn = on;
    this.engine.setTools(on ? TOOL_SPECS : []);
  }

  async send(text, s, hooks) {
    const engine = this.engine;
    this.stopRequested = false;
    this.setTools(!!s.tools);
    engine.setSampling({ temperature: s.temperature, topK: 64, topP: s.topP ?? 0.95, seed: Date.now() % 1e9 });
    engine.setNoRepeatNgram(s.noRepeatNgram || 0);
    const t0 = performance.now();
    const promptTokens = await engine.chatTurn(text, { system: s.system || null, think: s.think, maxTokens: s.maxTokens });
    const t1 = performance.now();
    let tokens = 0;
    for (let round = 0; ; round++) {
      while (!this.stopRequested && (await engine.next()) >= 0) {
        tokens++;
        const t = engine.text();
        if (!t.endsWith('�')) hooks.onText(t, '');
        await pause(); // a real task boundary, so the browser paints between tokens
      }
      hooks.onText(engine.text(), '');
      if (this.stopRequested || !s.tools || round >= MAX_TOOL_ROUNDS) break;
      const calls = engine.toolCalls();
      if (!calls.length) break;
      const results = [];
      for (const c of calls) {
        results.push({ name: c.name, content: await hooks.onTool(c) });
        if (this.stopRequested) break;
      }
      if (this.stopRequested) break;
      hooks.onNextReply();
      await engine.toolResults(results);
    }
    const t2 = performance.now();
    return { promptTokens, prefill: promptTokens / ((t1 - t0) / 1e3), tokens, decode: tokens / Math.max(1e-3, (t2 - t1) / 1e3), stopped: this.stopRequested };
  }

  stop() {
    this.stopRequested = true;
  }

  reset() {
    this.engine.reset();
  }
}

export function fmtStage(p) {
  const mb = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${(n / 1e6).toFixed(0)} MB`);
  switch (p.stage) {
    case 'waiting':
      return 'Waiting: the model is busy with another request…';
    case 'loading':
      return 'Loading the model…';
    case 'downloading':
      return `Downloading ${p.file}${p.total ? ` (${mb(p.done)} of ${mb(p.total)})` : ''}…`;
    case 'prompt':
      return `Reading the prompt: ${p.done} of ${p.total} tokens…`;
    default:
      return '';
  }
}

// Keep the first token immediate. For a burst of small network chunks,
// show only the latest accumulated text per display frame. Flush before
// tool calls, completion or cancellation, even in a background tab.
export function repaint(render) {
  let first = true;
  let frame;
  return {
    request() {
      if (first || typeof requestAnimationFrame !== 'function') {
        first = false;
        render();
      } else {
        frame ??= requestAnimationFrame(() => {
          frame = undefined;
          render();
        });
      }
    },
    flush() {
      if (frame == null) return;
      cancelAnimationFrame(frame);
      frame = undefined;
      render();
    },
  };
}

// Token IDs are available on complete replies. Normalize the message
// into the same shape as a streamed reply, keeping IDs out of history.
async function chatWithIds(api, body, hooks, signal, headers) {
  hooks.onStage?.('Waiting for the complete reply and token IDs…');
  const response = await api.post('v1/chat/completions', { ...body, stream: false }, { signal, headers });
  signal.throwIfAborted();
  const choice = response.choices?.[0];
  if (!choice?.message) throw new Error('The model returned no chat message.');
  const { content, reasoning_content, tool_calls } = choice.message;
  const prompt = response.prompt_token_ids;
  const reply = choice.token_ids;
  if (Array.isArray(prompt) && Array.isArray(reply)) hooks.onIds?.({ prompt, reply });
  return {
    id: response.id, content: content || '', reasoning: reasoning_content || '',
    usage: response.usage, finish: choice.finish_reason, logprobs: choice.logprobs?.content,
    toolCalls: (tool_calls || []).map(({ id, function: f }) => ({ id, name: f.name, arguments: f.arguments })),
  };
}

/// A model of the native backend through /v1/chat/completions. The conversation is kept here and
/// sent whole each turn; the server reuses its cache for the part it has seen.
export class HttpChat {
  constructor(api, model) {
    this.api = api;
    this.model = model;
    this.messages = [];
    this.ctl = null;
    this.stopped = false;
    this.supports = { images: true, tools: true, think: true, stages: true };
  }

  userMessage(text, media, { detail, imageTokens, task }) {
    const user = { role: 'user', ...(task ? { task } : {}) };
    if (!media?.length) return { ...user, content: text };
    const parts = [];
    for (const m of media) {
      if (m.kind === 'text') {
        parts.push({ type: 'file', file: m.fileId ? { file_id: m.fileId } : { file_data: m.url } });
      } else if (m.fileId) {
        const type = { image: 'image_url', video: 'video_url', audio: 'input_audio' }[m.kind];
        parts.push({ type, file_id: m.fileId });
      } else if (m.kind === 'image') parts.push({ type: 'image_url', image_url: { url: m.url } });
      else if (m.kind === 'video') parts.push({ type: 'video_url', video_url: { url: m.url } });
      else if (m.kind === 'audio') {
        const [head, data] = m.url.split(',');
        const format = /audio\/(?:x-)?(wav|wave|mpeg|mp3|flac|ogg|webm|mp4|aac)/.exec(head)?.[1]?.replace('mpeg', 'mp3').replace('wave', 'wav');
        parts.push({ type: 'input_audio', input_audio: { data, format: format || 'wav' } });
      }
    }
    if (text) parts.push({ type: 'text', text });
    return { ...user, content: parts, ...(detail ? { pan_and_scan: true } : {}),
      ...(imageTokens ? { max_soft_tokens: imageTokens } : {}) };
  }

  // Use the same history, generation prompt, thinking options and tools
  // when checking the context as when sending the next turn.
  request(s, previous, turn, round = 0) {
    // Force at most the first call of a turn. Follow-up requests must
    // let the model stop calling tools and give an answer.
    const first = !round && !s.task && s.tools && s.toolChoice;
    return {
      model: s.profile ? this.model + '@' + s.profile.name : this.model,
      messages: [
        ...(s.system ? [{ role: 'system', content: s.system }] : []),
        ...(s.reminder ? [{ role: 'latest_reminder', content: s.reminder }] : []),
        ...(s.options?.caption ? [] : previous), ...turn,
      ],
      max_tokens: s.maxTokens,
      temperature: s.temperature,
      top_p: s.topP,
      ...(s.noRepeatNgram > 0 ? { no_repeat_ngram_size: s.noRepeatNgram } : {}),
      reasoning_effort: s.think ? 'medium' : 'none',
      ...s.options,
      ...(first ? { tool_choice: first === 'required' ? first : { type: 'function', function: { name: first } } } : {}),
      tools: s.tools ? TOOL_SPECS.map(t => ({ type: 'function', function: t })) : undefined,
    };
  }

  count(text, settings, signal) {
    const body = this.request(settings, this.messages, [this.userMessage(text, null, settings)]);
    return this.api.post('v1/tokenize', { ...body, count_only: true }, { signal });
  }

  async suggestTitle({ system, reminder, tools, maxTokens }, signal) {
    const last = this.messages.at(-1);
    if (last?.role !== 'assistant') throw new Error('Finish a reply before asking for a title.');
    if (!Number.isInteger(maxTokens) || maxTokens < 1) throw new Error('Set a positive reply length.');
    const body = this.request({
      system, reminder, tools, maxTokens: Math.min(maxTokens, 48), temperature: 0,
    }, this.messages.slice(0, -1), [{ ...last, task: 'title' }]);
    const result = await this.api.post('v1/chat/completions', { ...body, stream: false }, { signal });
    const text = result.choices?.[0]?.message?.content?.trim();
    if (!text) throw new Error('The model returned no title.');
    return text;
  }

  // A turn can expand into several tool calls, or be a stand-alone caption
  // that doesn't contribute to history. Track the HTTP boundary separately
  // from the visible transcript. Editing only replaces history on success.
  checkpoint() {
    return this.messages.length;
  }

  // send() builds each new history on a slice. Keep the old array so
  // restoring a revision also restores tool calls and hidden reasoning,
  // without cloning inline media or replaying a request.
  captureHistory() {
    const messages = this.messages;
    return () => { this.messages = messages; };
  }

  async send(text, s, hooks) {
    const start = s.from ?? this.messages.length;
    if (!Number.isInteger(start) || start < 0 || start > this.messages.length) throw new Error('That turn is no longer available.');
    const previous = this.messages.slice(0, start);
    const headers = s.profile ? { 'X-Session-Id': s.profile.session } : undefined;
    this.stopped = false;
    const turn = [];
    let promptTokens = 0;
    let cachedTokens = null;
    let hostFallback = '';
    let finish;
    let tokens = 0;
    let usageTokens = 0;
    let firstAt = 0;
    let content = '';
    let reasoning = '';
    let pending = false;
    // The reply as the server takes it back: with its reasoning, which the formats that keep a
    // past reply's reasoning (through a round of tool calls, DeepSeek V4.1) write again.
    const reply = () => ({ role: 'assistant', content, ...(reasoning ? { reasoning_content: reasoning } : {}) });
    const t0 = performance.now();
    try {
      this.ctl = new AbortController();
      const media = [];
      for (const a of s.images || []) {
        if (!a.file) media.push(a);
        else {
          const files = this.api.files;
          if (!a.file.file_id) hooks.onStage?.(`${files.wants(a.file) ? 'Uploading' : 'Reading'} ${a.name}…`);
          const value = await files.dataUrl(a.file, this.ctl.signal);
          media.push(value.startsWith('file-') ? { kind: a.kind, fileId: value } : { kind: a.kind, url: value });
        }
      }
      turn.push(this.userMessage(text, media, s));
      for (let round = 0; !this.stopped; round++) {
        content = '';
        reasoning = '';
        this.ctl = new AbortController();
        const body = this.request(s, previous, turn, round);
        let r;
        if (body.return_token_ids) {
          r = await chatWithIds(this.api, body, hooks, this.ctl.signal, headers);
          content = r.content;
          reasoning = r.reasoning;
          hooks.onText(content, reasoning);
        } else {
          pending = true;
          const paint = repaint(() => hooks.onText(content, reasoning));
          try {
            r = await this.api.chatStream(body, {
              progress: (p) => hooks.onStage?.(fmtStage(p)),
              delta: (d) => {
                if (!firstAt) firstAt = performance.now();
                content += d.content;
                reasoning += d.reasoning;
                tokens++;
                paint.request();
              },
            }, this.ctl.signal, headers);
          } finally {
            paint.flush();
          }
        }
        pending = false;
        finish = r.finish;
        if (s.profile && r.id) hooks.onEpisode?.(r.id);
        // Each tool round can have its own visible assistant message.
        // Diagnostics stay with the transcript, outside prompt history.
        if (r.logprobs?.length) hooks.onLogprobs?.(r.logprobs);
        if (r.usage) {
          // Later rounds count the same conversation again, plus tool results.
          if (round === 0) {
            promptTokens = r.usage.prompt_tokens ?? 0;
            const cached = r.usage.prompt_tokens_details?.cached_tokens;
            if (Number.isSafeInteger(cached) && cached >= 0 && cached <= promptTokens) cachedTokens = cached;
          }
          if (typeof r.usage.host_fallback === 'string') hostFallback ||= r.usage.host_fallback;
          usageTokens += r.usage.completion_tokens || 0;
        }
        const assistant = reply();
        turn.push(assistant);
        if (!r.toolCalls.length || !s.tools || this.stopped || round >= MAX_TOOL_ROUNDS) break;
        for (const [i, c] of r.toolCalls.entries()) {
          let args = {};
          try {
            args = JSON.parse(c.arguments || '{}');
          } catch {
            args = { _raw: c.arguments };
          }
          const result = await hooks.onTool({ name: c.name, arguments: args });
          // Record a call and its result together, so a stop leaves no unanswered calls.
          const id = c.id || `call_${round}_${i}`;
          assistant.tool_calls ??= [];
          assistant.tool_calls.push({ id, type: 'function', function: { name: c.name, arguments: c.arguments } });
          turn.push({ role: 'tool', tool_call_id: id, content: result });
          if (this.stopped) break;
        }
        if (this.stopped) break;
        hooks.onNextReply();
      }
    } catch (e) {
      if (e.name !== 'AbortError') throw e;
      // Stopped: the reply as far as it went.
      if (pending) turn.push(reply());
    } finally {
      this.ctl = null;
    }
    // A failed request must not mutate the original conversation.
    if (turn.length > 1) {
      this.messages = previous;
      if (s.textHistory) {
        // The Small encoder accepts one recording in the final user turn. Retain
        // completed text pairs only. A caption is an independent request.
        if (!s.options?.caption && text.trim() && turn[1]?.content?.trim()) {
          this.messages.push({ role: 'user', content: text }, turn[1]);
        }
      } else this.messages.push(...turn);
    }
    const t2 = performance.now();
    const t1 = firstAt || t2;
    const generated = usageTokens || tokens;
    const fresh = promptTokens - (cachedTokens ?? 0);
    return {
      promptTokens, cachedTokens, hostFallback, finish,
      firstTokenMs: firstAt ? firstAt - t0 : null,
      elapsedMs: t2 - t0,
      committed: turn.length > 1,
      prefill: firstAt ? fresh / Math.max(1e-3, (t1 - t0) / 1e3) : 0,
      tokens: generated,
      // The first token already arrived at t1. A one-token reply has
      // no inter-token interval from which to estimate the decode rate.
      decode: firstAt ? Math.max(0, generated - 1) / Math.max(1e-3, (t2 - t1) / 1e3) : 0,
      stopped: this.stopped,
    };
  }

  stop() {
    this.stopped = true;
    this.ctl?.abort();
  }

  reset() {
    this.messages = [];
  }
}

export { runTool };
