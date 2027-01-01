<script setup>
import SettingsPanel from './SettingsPanel.vue';
import FileSource from './FileSource.vue';
import { mediaUrl, releaseUrl } from '../lib/files.js';
// The conversation: transcript, composer, reply settings and the last reply's speed. It drives a
// chat session (lib/chat.js): the wasm engine of this tab or a model of the native backend. The
// model section of the side column comes from the parent (slot "model"), and more sections can
// follow (slot "after").
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue';
import Reply from './Reply.vue';
import CopyText from './CopyText.vue';
import { runTool } from '../lib/tools.js';

const props = defineProps({
  session: { type: Object, default: null },
  modelName: { type: String, default: '' },
  modelSource: { type: String, default: '' },
  // The session can take a message (a model is loaded and idle).
  ready: { type: Boolean, default: false },
  log: { type: Function, default: () => {} },
  auto: { type: Boolean, default: false },
  system: { type: String, default: '' },
  // Native models: attachments, top-p.
  native: { type: Boolean, default: false },
  imageChat: { type: String, default: '' },
  audioChat: { type: Boolean, default: false },
  capabilities: Array,
  contextLength: Number,
  toolsAvailable: { type: Boolean, default: true },
  initialDraft: { type: String, default: '' },
  initialTemperature: { type: Number, default: 0.7 },
  initialMaxTokens: { type: Number, default: 512 },
  initialTools: { type: Boolean, default: true },
});
const emit = defineEmits(['busy', 'error', 'reset-system', 'tools']);

const messages = ref([]); // { role: 'user' | 'model' | 'tool', text, thinking, media, name, args, result, running }
const draft = ref(props.initialDraft);
const edit = ref(null);
const lastUser = computed(() => messages.value.findLastIndex(m => m.role === 'user'));
const follow = ref(true);
let replacing = null;
function editTurn(index) {
  edit.value = { index, text: messages.value[index].text };
  nextTick(() => transcript.value?.querySelector('.edit-turn textarea')?.focus());
}
function followScroll() {
  const el = transcript.value;
  if (el?.clientHeight) follow.value = el.scrollHeight - el.clientHeight - el.scrollTop < 80;
}
function jumpToEnd() {
  follow.value = true;
  scrollDown();
}
const temperature = ref(props.initialTemperature);
const topP = ref(0.95);
const noRepeatNgram = ref(0);
const maxTokens = ref(props.initialMaxTokens);
const think = ref(false);
const effort = ref('medium');
const budget = ref(50);
const history = ref('');
const sampling = ref({});
const stops = ref('');
const format = ref('');
const schema = ref('{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}');
const useTools = ref(props.initialTools);
const systemText = ref(props.system);
const restrictedChat = computed(() => props.audioChat || !!props.imageChat);
const context = computed(() => props.audioChat ? 16384 : props.imageChat ? (props.imageChat === 'bagel' ? 8192 : 4096) : props.contextLength || 0);
const canThink = computed(() => !props.capabilities?.length || props.capabilities.includes('thinking'));
const thinkingOn = computed(() => think.value && canThink.value);
const mediaKinds = computed(() => {
  if (props.audioChat) return ['audio'];
  if (props.imageChat) return ['image'];
  return ['image', 'audio', 'video'].filter(kind => !props.capabilities?.length || props.capabilities.includes(kind + '-input'));
});
const accepts = computed(() => mediaKinds.value.map(kind => kind + '/*').join(','));
const replyLimit = computed(() => context.value ? context.value - 1 : 32768);
const editedSystem = ref(false);
const stats = ref(null);
const generating = ref(false);
const stage = ref('');
const error = ref('');
const transcript = ref(null);
const attachments = ref([]); // { url, kind, name }
const fileInput = ref(null);
const detail = ref(false);
const caption = ref(false);
const canCrop = computed(() => props.native && /minicpm[-_ ]?o|gemma[-_ ]?3[-_ ]/i.test([props.modelSource, props.modelName].join(' ')));

watch(
  () => props.system,
  (s) => { if (!editedSystem.value) systemText.value = s; },
);
watch(generating, (g) => emit('busy', g));
// Another model (or the same one loaded again): a new conversation.
watch(
  () => props.session,
  (_, old) => {
    if (generating.value) old?.stop();
    generating.value = false;
    stage.value = '';
    releaseMessages();
    messages.value = [];
    editedSystem.value = false;
    systemText.value = props.system;
    detail.value = false;
    caption.value = false;
    stats.value = null;
    error.value = '';
  },
);

const canSend = computed(() => props.ready && !generating.value &&
  (props.audioChat && caption.value ? attachments.value.length === 1 : draft.value.trim() || attachments.value.length));

function toolLabel(m) {
  if (m.name === 'get_datetime') return m.running ? 'Checking the date and time…' : 'Checked the date and time';
  if (m.name === 'run_javascript') return m.running ? 'Running JavaScript…' : 'Ran JavaScript';
  return m.running ? `Calling ${m.name}…` : `Called ${m.name}`;
}

async function scrollDown() {
  await nextTick();
  const el = transcript.value;
  if (el && follow.value) el.scrollTop = el.scrollHeight;
}

function friendly(e) {
  const m = String(e?.message || e);
  if (/unreachable|out of memory|allocation/i.test(m)) {
    return 'The model did not fit in this tab’s memory. Try a smaller model, or a folder written by oxinfer --save-quantized.';
  }
  if (/Failed to fetch|NetworkError/i.test(m)) return props.native ? 'The oxinfer server could not be reached.' : 'The download failed. Check the connection and that the URL allows cross-origin requests.';
  return m;
}

function nativeOptions(media, captioning) {
  if (!Number.isInteger(maxTokens.value) || maxTokens.value < 1 || maxTokens.value > replyLimit.value) {
    throw new Error(context.value ? `Leave room for the input within ${context.value} tokens.` : 'Choose a reply length between 1 and 32768 tokens.');
  }
  const invalid = media.find(a => !mediaKinds.value.includes(a.kind));
  if (invalid) throw new Error(`Remove ${invalid.name} or choose a model that takes ${invalid.kind}.`);
  const options = { reasoning_effort: thinkingOn.value ? (effort.value === 'budget' ? budget.value : effort.value) : 'none' };
  if (canThink.value && history.value) options.drop_thinking = history.value === 'drop';
  for (const [key, value] of Object.entries(sampling.value)) if (Number.isFinite(value)) options[key] = value;
  if (stops.value) options.stop = stops.value.split('\n').filter(Boolean);
  if (props.audioChat) {
    if (media.length > 1 || media.some((item) => item.kind !== 'audio')) throw new Error('Attach at most one recording to the question.');
    return { top_k: options.top_k, seed: options.seed, stop: options.stop, reasoning_effort: undefined, caption: captioning || undefined };
  }
  if (props.imageChat) {
    if (media.some((item) => item.kind !== 'image')) throw new Error('This model accepts images and text.');
    return { top_k: options.top_k, seed: options.seed, stop: options.stop, reasoning_effort: props.imageChat === 'bagel' && think.value ? 'medium' : 'none' };
  }
  if (format.value === 'json_object') options.response_format = { type: 'json_object' };
  if (format.value === 'json_schema') {
    let definition;
    try { definition = JSON.parse(schema.value); } catch { throw new Error('Enter a valid JSON schema.'); }
    if (!definition || typeof definition !== 'object' || Array.isArray(definition)) throw new Error('The schema must be a JSON object.');
    options.response_format = { type: 'json_schema', json_schema: { name: 'reply', strict: true, schema: definition } };
  }
  return options;
}

async function send() {
  if (!canSend.value || edit.value) return;
  await submit(draft.value.trim());
}

async function submit(text, index = null) {
  const session = props.session;
  const original = index == null ? null : messages.value[index];
  if (!session || generating.value || !props.ready || (original && original.role !== 'user')) return;
  const media = original?.media ?? attachments.value;
  if (!text && !media.length) return;
  const captioning = original?.caption ?? caption.value;
  const useDetail = original?.detail ?? (canCrop.value && detail.value && media.some(m => m.kind === 'image'));
  const from = original?.from ?? session.checkpoint?.();
  let options;
  try {
    if (props.native) options = nativeOptions(media, captioning);
  } catch (e) {
    error.value = e.message;
    return;
  }
  const current = () => !disposed && props.session === session;
  if (original) {
    replacing = messages.value.splice(index);
    edit.value = null;
  } else {
    draft.value = '';
    attachments.value = [];
  }
  follow.value = true;
  error.value = '';
  stage.value = '';
  generating.value = true;
  messages.value.push({ role: 'user', text, media, from, caption: captioning, detail: useDetail });
  messages.value.push({ role: 'model', text: '', thinking: '' });
  let reply = messages.value[messages.value.length - 1];
  await scrollDown();
  if (!current()) return;
  let n = 0;
  try {
    const st = await session.send(
      text,
      {
        options, from, images: media, detail: useDetail, system: options?.caption ? '' : systemText.value.trim(),
        think: thinkingOn.value, maxTokens: maxTokens.value, temperature: temperature.value, topP: topP.value,
        textHistory: props.audioChat, noRepeatNgram: restrictedChat.value ? 0 : noRepeatNgram.value,
        tools: props.toolsAvailable && !restrictedChat.value && useTools.value,
      },
      {
        onText(t, thinking) {
          if (!current()) return;
          reply.text = t;
          reply.thinking = thinking;
          stage.value = '';
          if (++n % 8 === 0) scrollDown();
        },
        onStage(s) {
          if (current()) stage.value = s;
        },
        async onTool(c) {
          if (!current()) return 'Stopped';
          if (!reply.text.trim() && !reply.thinking) messages.value.splice(messages.value.indexOf(reply), 1);
          messages.value.push({ role: 'tool', name: c.name, args: c.arguments, result: '', running: true });
          const m = messages.value[messages.value.length - 1];
          await scrollDown();
          if (!current()) return 'Stopped';
          m.result = await runTool(c);
          if (!current()) return 'Stopped';
          m.running = false;
          props.log(`[tool ${c.name}(${JSON.stringify(c.arguments)}) -> ${m.result.replace(/\n/g, '\\n').slice(0, 300)}]`);
          return m.result;
        },
        onNextReply() {
          if (!current()) return;
          messages.value.push({ role: 'model', text: '', thinking: '' });
          reply = messages.value[messages.value.length - 1];
          scrollDown();
        },
      },
    );
    if (!current()) return;
    if (original && !st.committed) restoreOriginal(index);
    else {
      stats.value = st;
      reply.stats = st;
      if (replacing) {
        releaseMedia(replacing.slice(1));
        replacing = null;
      }
    }
    props.log(`[prefill ${st.promptTokens} tok at ${st.prefill.toFixed(1)} tok/s | decode ${st.tokens} tok at ${st.decode.toFixed(1)} tok/s]`);
    if (props.auto) props.log(`[output] ${reply.text.replace(/\n/g, '\\n')}`);
  } catch (e) {
    if (!current()) return;
    error.value = friendly(e);
    props.log(`[error] ${e.message || e}`);
    if (original) restoreOriginal(index);
    else if (!reply.text && !reply.thinking && messages.value.includes(reply)) messages.value.splice(messages.value.indexOf(reply), 1);
    emit('error', e);
  }
  stage.value = '';
  generating.value = false;
  scrollDown();
}

function restoreOriginal(index) {
  messages.value = [...messages.value.slice(0, index), ...replacing];
  replacing = null;
}

function stop() {
  props.session?.stop();
}

function newConversation() {
  if (!props.session || generating.value) return;
  props.session.reset();
  releaseMessages();
  messages.value = [];
  stats.value = null;
  error.value = '';
}

function onKey(e) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send();
  }
}

function readUrl(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(r.error);
    r.readAsDataURL(file);
  });
}

function releaseMedia(list) {
  for (const m of list) m.media?.forEach(a => releaseUrl(a.url));
}

function releaseMessages() {
  releaseMedia(messages.value);
  if (replacing) releaseMedia(replacing.slice(1));
  replacing = null;
  edit.value = null;
}

function removeAttachment(index) {
  const [a] = attachments.value.splice(index, 1);
  releaseUrl(a.url);
}

let disposed = false;
onBeforeUnmount(() => {
  disposed = true;
  releaseMessages();
  attachments.value.forEach((a) => releaseUrl(a.url));
  if (generating.value) stop();
});

function reuse(file) {
  const kind = file.type.split('/')[0];
  if (!mediaKinds.value.includes(kind)) {
    error.value = `${file.name} is not supported by ${props.modelName}.`;
    return;
  }
  attachments.value.push({ file, kind, name: file.name, url: mediaUrl(file) });
}

async function attach(e) {
  for (const f of e.target.files || []) {
    const kind = f.type.startsWith('image/') ? 'image' : f.type.startsWith('audio/') ? 'audio' : f.type.startsWith('video/') ? 'video' : null;
    if (!mediaKinds.value.includes(kind)) {
      error.value = `${f.name} is not supported by ${props.modelName}.`;
      continue;
    }
    if (props.session?.api?.files?.wants(f)) reuse(f);
    else attachments.value.push({ url: await readUrl(f), kind, name: f.name });
  }
  e.target.value = '';
}

function resetSystem() {
  editedSystem.value = false;
  systemText.value = props.system;
  emit('reset-system');
}
function onToolsChange() {
  emit('tools', useTools.value);
  if (!props.native) newConversation();
}

// The parent's "new conversation" (a model change).
defineExpose({ newConversation, send, draft, messages, useTools });
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="modelName" :required="!modelName">
      <slot name="model" />

      <section v-if="stats" aria-labelledby="speed-h">
        <h2 id="speed-h">Last reply</h2>
        <dl class="speed">
          <dt>Prompt</dt>
          <dd>{{ stats.promptTokens }} tokens at {{ stats.prefill.toFixed(0) }} per second</dd>
          <dt>Reply</dt>
          <dd>{{ stats.tokens }} tokens at {{ stats.decode.toFixed(1) }} per second{{ stats.stopped ? ', stopped' : '' }}</dd>
        </dl>
      </section>

      <details class="more" :open="native">
        <summary>Settings</summary>
        <label class="inline">Temperature <input v-model.number="temperature" class="num" type="number" min="0" max="2" step="0.1" /></label>
        <label v-if="native" class="inline">Top-p <input v-model.number="topP" class="num" type="number" min="0.05" max="1" step="0.05" /></label>
        <label v-if="!restrictedChat" class="inline" title="No run of this many tokens appears twice in the conversation (0: off)">No repeated runs of <input v-model.number="noRepeatNgram" class="num" type="number" min="0" max="64" step="1" /> tokens</label>
        <label class="inline">Longest reply <input v-model.number="maxTokens" class="num" type="number" min="1" :max="replyLimit" step="1" /> tokens</label>
        <template v-if="audioChat">
          <label class="inline"><input type="checkbox" v-model="caption" /> Caption a recording</label>
          <p v-if="caption" class="hint">Attach one recording of up to five minutes. Captions use only this turn.</p>
          <p v-else class="hint">Ask a question or attach one recording of up to five minutes. Only text carries over to later turns.</p>
        </template>
        <p v-else-if="imageChat === 'janus'" class="hint">Janus accepts text and pictures. Each picture uses 578 of the 4096 tokens shared by the conversation and reply.</p>
        <template v-else-if="imageChat === 'bagel'">
          <p class="hint">BAGEL accepts text and pictures. The conversation, pictures and reply share 8192 positions.</p>
          <label class="inline"><input v-model="think" type="checkbox" /> Let the model think first</label>
        </template>
        <template v-else>
          <label v-if="canThink" class="inline"><input v-model="think" type="checkbox" /> Let the model think first</label>
          <label v-if="native && thinkingOn" class="inline">Reasoning effort
            <select v-model="effort">
              <option v-for="level in ['minimal', 'low', 'medium', 'high', 'xhigh', 'max']" :key="level">{{ level }}</option>
              <option value="budget">Custom</option>
            </select>
          </label>
          <label v-if="native && thinkingOn && effort === 'budget'" class="inline">Budget (1–100) <input type="number" class="num" min="1" max="100" v-model="budget" /></label>
          <label v-if="toolsAvailable" class="inline"><input v-model="useTools" type="checkbox" @change="onToolsChange" /> Let the model use tools</label>
          <p v-if="toolsAvailable" class="hint">It can read the date and time, and run JavaScript in a sandboxed worker of this page with no network or storage access.</p>
        </template>
        <label v-if="!audioChat || !caption" class="block">System prompt
          <textarea v-model="systemText" @input="editedSystem = true" class="sys" rows="7" spellcheck="false" aria-label="System prompt"></textarea>
        </label>
        <p class="hint">
          {{ audioChat && caption ? 'Caption mode skips the system prompt.' : native ? 'Sent with every message.' : 'Applies from the next conversation.' }}
          <button class="link" type="button" :disabled="!session" @click="resetSystem">Reset</button>
        </p>
      </details>

      <details v-if="native" class="more">
        <summary>Sampling and output</summary>
        <label class="inline">Top-k <input v-model="sampling.top_k" class="num" type="number" min="0" placeholder="default" /></label>
        <label v-if="!restrictedChat" class="inline">Min-p <input v-model="sampling.min_p" class="num" type="number" min="0" max="1" step="0.01" placeholder="default" /></label>
        <label v-if="!restrictedChat" class="inline">Repetition penalty <input v-model="sampling.repetition_penalty" class="num" type="number" min="0.01" step="0.05" placeholder="default" /></label>
        <label class="inline">Seed <input v-model="sampling.seed" class="num" type="number" placeholder="random" /></label>
        <label class="block">Stop sequences, one per line<textarea v-model="stops" class="field" rows="2"></textarea></label>
        <label v-if="!restrictedChat && canThink" class="block">Previous reasoning
          <select class="field" v-model="history"><option value="">Model default</option><option value="keep">Keep</option><option value="drop">Drop</option></select>
        </label>
        <label v-if="!restrictedChat" class="block">Reply format
          <select class="field" v-model="format"><option value="">Text</option><option value="json_object">JSON object</option><option value="json_schema">JSON schema</option></select>
        </label>
        <label v-if="!restrictedChat && format === 'json_schema'" class="block">Schema
          <textarea v-model="schema" class="field mono" rows="6" spellcheck="false"></textarea>
        </label>
      </details>
      <slot name="after" />
    </SettingsPanel>

    <section class="chat" aria-label="Conversation">
      <div ref="transcript" class="transcript" @scroll.passive="followScroll" aria-live="polite">
        <p v-if="!messages.length" class="empty">
          {{ ready ? 'Ask it something.' : native ? 'Load a chat model, then ask it something.' : 'Load a model, then ask it something.' }}
        </p>
        <template v-for="(m, i) in messages" :key="i">
          <details v-if="m.role === 'tool'" class="tool" :open="m.name === 'run_javascript' && !m.running">
            <summary>{{ toolLabel(m) }}</summary>
            <pre v-if="m.name === 'run_javascript'" class="code">{{ m.args.code }}</pre>
            <pre v-if="m.result" class="result">{{ m.result }}</pre>
          </details>
          <article v-else :class="['msg', m.role]">
            <div class="turn-header">
              <h3 class="who">{{ m.role === 'user' ? 'You' : modelName }}</h3>
              <template v-if="m.role === 'user' && native && !generating && !edit">
                <button v-if="!m.caption" type="button" class="link" @click="editTurn(i)">Edit</button>
                <button v-if="i === lastUser" type="button" class="link" @click="submit(m.text, i)">Retry</button>
              </template>
              <CopyText v-if="m.text" :text="m.text" :label="m.role === 'user' ? 'Copy message' : 'Copy reply'" />
              <button v-if="m.role === 'model' && m.text && m.text.length <= 131072 && (!generating || i !== messages.length - 1)"
                type="button" class="link" @click="m.plain = !m.plain">{{ m.plain ? 'Formatted' : 'Plain text' }}</button>
            </div>
            <template v-if="m.role === 'user'">
              <div v-if="m.media?.length" class="media">
                <template v-for="(a, j) in m.media" :key="j">
                  <img v-if="a.kind === 'image'" :src="a.url" :alt="a.name" />
                  <audio v-else-if="a.kind === 'audio'" :src="a.url" controls></audio>
                  <video v-else :src="a.url" controls muted></video>
                </template>
              </div>
              <form v-if="edit?.index === i" class="edit-turn" @submit.prevent="submit(edit.text.trim(), i)">
                <textarea v-model="edit.text" class="field" rows="4" aria-label="Edit message" @keydown.esc.prevent="edit = null"></textarea>
                <p class="hint">Sending this edit replaces the reply and any later turns.</p>
                <div class="actions">
                  <button class="primary" type="submit" :disabled="!edit.text.trim() && !m.media?.length">Send edit</button>
                  <button class="quiet" type="button" @click="edit = null">Cancel edit</button>
                </div>
              </form>
              <p v-else-if="m.text" class="said">{{ m.text }}</p>
            </template>
            <template v-else>
              <details v-if="m.thinking" class="thought" :open="!m.text">
                <summary>{{ !m.text && generating && i === messages.length - 1 ? 'Thinking…' : 'Thought' }}</summary>
                <p>{{ m.thinking }}</p>
              </details>
              <Reply v-if="m.text" :text="m.text" :plain="m.plain" :streaming="generating && i === messages.length - 1" />
              <p v-else-if="!m.thinking && !m.stats" class="thinking">
                {{ i === messages.length - 1 && stage ? stage : i > 0 && messages[i - 1].role === 'tool' ? 'Reading the result…' : 'Reading your message…' }}
              </p>
              <p v-if="m.stats" class="metrics">
                <span v-if="m.stats.stopped">Stopped</span>
                <span v-if="m.stats.firstTokenMs != null">First token {{ (m.stats.firstTokenMs / 1000).toFixed(2) }} s</span>
                <span v-if="m.stats.tokens">{{ m.stats.tokens }} tokens · {{ m.stats.decode.toFixed(1) }} tok/s</span>
                <span v-if="m.stats.elapsedMs != null">{{ (m.stats.elapsedMs / 1000).toFixed(2) }} s total</span>
              </p>
            </template>
          </article>
        </template>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
      </div>

      <form class="composer" @submit.prevent="send">
        <button v-if="!follow && messages.length" type="button" class="jump quiet" @click="jumpToEnd">↓ Latest</button>
        <div v-if="attachments.length" class="attached" aria-label="Attachments">
          <span v-for="(a, i) in attachments" :key="i" class="chip">
            {{ a.kind }}: {{ a.name }}
            <button type="button" class="link" :aria-label="`Remove ${a.name}`" @click="removeAttachment(i)">×</button>
          </span>
          <label v-if="canCrop && attachments.some((a) => a.kind === 'image')" title="Include detail crops for large MiniCPM-o images or elongated Gemma 3 images. This uses more tokens.">
            <input v-model="detail" type="checkbox" /> Include detail crops
          </label>
        </div>
        <textarea
          v-model="draft"
          rows="2"
          :placeholder="ready || generating ? 'Message' : 'Load a model first'"
          aria-label="Message"
          :disabled="!session"
          @keydown="onKey"
        ></textarea>
        <div class="actions">
          <button v-if="generating" type="button" class="primary" @click="stop">Stop</button>
          <button v-else type="submit" class="primary" :disabled="!canSend || !!edit">Send</button>
          <button type="button" class="quiet" :disabled="generating || !messages.length" @click="newConversation">New conversation</button>
          <template v-if="native && session?.supports?.images && mediaKinds.length">
            <input ref="fileInput" class="sr-only" type="file" :accept="accepts" :multiple="!audioChat" tabindex="-1" aria-hidden="true" @change="attach" />
            <button type="button" class="quiet" :disabled="!session" :title="'Attach ' + mediaKinds.join(', ')" @click="fileInput.click()">Attach…</button>
            <FileSource target="chat" :accept="mediaKinds.join(',')" label="Attach temporary file" @pick="reuse" />
          </template>
        </div>
      </form>
    </section>
  </main>
</template>

<style scoped>
.turn-header, .metrics { display: flex; flex-wrap: wrap; align-items: baseline; gap: .2rem .8rem; }
.turn-header { margin-bottom: .35rem; font-size: .82rem; }
.turn-header .who { margin-right: auto; overflow-wrap: anywhere; }
.metrics { margin: .6rem 0 0; color: var(--muted); font-size: .82rem; font-variant-numeric: tabular-nums; }
.composer { position: relative; }
.jump { position: absolute; left: 50%; transform: translateX(-50%); bottom: calc(100% + .5rem); border-radius: 2rem; background: var(--surface); }

.media {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin: 0.2rem 0 0.4rem;
}
.media img,
.media video {
  max-width: min(100%, 18rem);
  max-height: 14rem;
  border-radius: 4px;
  box-shadow: 0 0 0 1px var(--line);
}
.thought {
  margin: 0 0 0.5rem;
  padding: 0.3rem 0.7rem;
  border-left: 3px solid var(--line);
  color: var(--muted);
  font-size: 0.9rem;
}
.thought summary {
  cursor: pointer;
  font-family: var(--display);
  font-weight: 600;
}
.thought p {
  margin: 0.3rem 0 0;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.attached {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-bottom: 0.4rem;
}
.chip {
  display: inline-flex;
  gap: 0.4rem;
  align-items: center;
  padding: 0.1rem 0.5rem;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--paper);
  font-size: 0.85rem;
}
.chat .error {
  max-width: 68ch;
}
</style>
