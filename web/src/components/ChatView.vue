<script setup>
import ImageTokens, { imageTokenIssue } from './ImageTokens.vue';
import SettingsPanel from './SettingsPanel.vue';
import FileSource from './FileSource.vue';
import { acceptFiles, mediaUrl, releaseUrl, textFile } from '../lib/files.js';
// The conversation: transcript, composer, reply settings and the last reply's speed. It drives a
// chat session (lib/chat.js): the wasm engine of this tab or a model of the native backend. The
// model section of the side column comes from the parent (slot "model"), and more sections can
// follow (slot "after").
import { computed, defineAsyncComponent, inject, markRaw, nextTick, onBeforeUnmount, onDeactivated, ref, shallowRef, watch } from 'vue';
import { allModels, modelsOf, store } from '../lib/native.js';
import DraftInsert from './DraftInsert.vue';
import TextActions from './TextActions.vue';
import Reply from './Reply.vue';
import ReplyFormat, { defaultSchema, replyFormat } from './ReplyFormat.vue';
import CopyText from './CopyText.vue';
import TokenProbabilities from './TokenProbabilities.vue';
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
  fermion: Boolean,
  capabilities: Array,
  contextLength: Number,
  toolsAvailable: { type: Boolean, default: true },
  initialDraft: { type: String, default: '' },
  initialTemperature: { type: Number, default: 0.7 },
  initialMaxTokens: { type: Number, default: 512 },
  initialTools: { type: Boolean, default: true },
});
const emit = defineEmits(['busy', 'error', 'reset-system', 'tools']);
const openText = inject('openText');
const openLearning = inject('openLearning');
const DeepSeekTitle = defineAsyncComponent(() => import('./DeepSeekTitle.vue'));
const ChatTokenIds = defineAsyncComponent(() => import('./ChatTokenIds.vue'));
const ChatProfile = defineAsyncComponent(() => import('./ChatProfile.vue'));
const ProfileOutcome = defineAsyncComponent(() => import('./ProfileOutcome.vue'));
const profile = shallowRef(null);
const learning = computed(() => props.native && store.status?.profiles_enabled && store.status.role !== 'user' &&
  modelsOf('language').some(m => !m.remote && m.id === props.modelName));
const background = computed(() => props.native && store.status?.response_storage && modelsOf('responses').some(m => m.id === props.modelName));
const compare = computed(() => props.native && modelsOf('chat').length > 1);

const messages = ref([]); // { role: 'user' | 'model' | 'tool', text, thinking, media, name, args, result, running }
const draft = ref(props.initialDraft);
const edit = ref(null);
const lastUser = computed(() => messages.value.findLastIndex(m => m.role === 'user'));
const follow = ref(true);
let replacing = null;
const alternative = shallowRef(null);
function editTurn(index) {
  edit.value = { index, text: messages.value[index].text, task: messages.value[index].task };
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
const fermionEffort = ref('medium');
const thinkingBudget = ref('');
const budget = ref(50);
const history = ref('');
const sampling = ref({});
const inspect = ref(false);
const returnIds = ref(false);
const topLogprobs = ref(3);
const stops = ref('');
const format = ref('');
const schema = ref(defaultSchema);
const useTools = ref(props.initialTools);
const toolChoice = ref('');
const systemText = ref(props.system);
const restrictedChat = computed(() => props.audioChat || !!props.imageChat);
const fullSampling = computed(() => !restrictedChat.value && !props.fermion);
const deepSeek4 = computed(() => props.native && fullSampling.value &&
  [props.modelSource, props.modelName].some(value => /deepseek[-_ ]?v4(?:[._]?1)?(?!\d|[._]\d)/i.test(value)));
const tasks = {
  action: 'Decide whether to search',
  query: 'Suggest search queries',
  authority: 'Assess source requirements',
  domain: 'Identify the topic',
  read_url: 'Choose URLs to read',
};
const task = ref('');
const reminder = ref('');
const context = computed(() => props.audioChat ? 16384 : props.imageChat ? (props.imageChat === 'bagel' ? 8192 : 4096) : props.contextLength || 0);
const canThink = computed(() => !props.capabilities?.length || props.capabilities.includes('thinking'));
const thinkingOn = computed(() => think.value && canThink.value);
const mediaKinds = computed(() => {
  if (props.fermion) return [];
  if (props.audioChat) return ['audio'];
  if (props.imageChat) return ['image'];
  const kinds = ['image', 'audio', 'video'].filter(kind => !props.capabilities?.length || props.capabilities.includes(kind + '-input'));
  if (props.native) kinds.push('text');
  return kinds;
});
const accepts = computed(() => acceptFiles(mediaKinds.value));
const mediaNames = computed(() => new Intl.ListFormat('en', { type: 'disjunction' }).format(
  mediaKinds.value.map(kind => ({ image: 'an image', audio: 'a recording', video: 'a video', text: 'a text file' })[kind]),
));
const replyLimit = computed(() => context.value ? context.value - 1 : 32768);
const editedSystem = ref(false);
const stats = ref(null);
const generating = ref(false);
const stage = ref('');
const error = ref('');
const transcript = ref(null);
const attachments = ref([]); // { file, url (preview only), kind, name }
const fileInput = ref(null);
const composer = ref(null);
const dragDepth = ref(0);
const attachmentError = ref('');
const canAttach = computed(() => props.native && props.session?.supports?.images && mediaKinds.value.length);
const imageTokens = ref('');
const canBudget = computed(() => props.native && fullSampling.value && attachments.value.some(a => a.kind === 'image'));
const profileIssue = computed(() => {
  if (profile.value && (!learning.value || allModels().some(m => m.id === props.modelName + '@' + profile.value.name))) {
    return 'This profile is no longer available. Start a new conversation to continue without logging.';
  }
  return '';
});
const mismatch = computed(() => {
  if (profileIssue.value) return profileIssue.value;
  if (canBudget.value && imageTokenIssue(imageTokens.value)) return imageTokenIssue(imageTokens.value);
  const invalid = attachments.value.find(a => !mediaKinds.value.includes(a.kind));
  if (invalid) return `Remove ${invalid.name} or choose a model that takes ${invalid.kind}.`;
  if (props.audioChat && attachments.value.length > 1) return 'Attach at most one recording to the question.';
  return '';
});
const starters = computed(() => {
  if (props.audioChat && caption.value) return [];
  if (!attachments.value.length) return [
    ['Explain a concept', 'Explain this concept with a simple example: '],
    ['Polish a draft', 'Rewrite this draft for clarity while keeping my tone:\n\n'],
    ['Compare options', 'Compare the trade-offs between '],
  ];
  const kind = attachments.value[0].kind;
  if (kind === 'audio') return [['Transcribe', 'Transcribe this recording.'], ['Summarize', 'Summarize the main points in this recording.']];
  if (kind === 'text') return [['Summarize', 'Summarize the attached text.'], ['Review', 'Review the attached text and suggest improvements.']];
  if (kind === 'video') return [['Describe scenes', 'Describe the main events in this video in chronological order.']];
  return [['Describe', 'Describe what you see.'], ['Read text', 'Extract the visible text and preserve the line breaks.']];
});
function startWith(text) {
  draft.value = text;
  nextTick(() => composer.value?.focus());
}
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
    profile.value = null;
    editedSystem.value = false;
    systemText.value = props.system;
    detail.value = false;
    imageTokens.value = '';
    toolChoice.value = '';
    task.value = reminder.value = '';
    returnIds.value = false;
    caption.value = false;
    attachmentError.value = '';
    dragDepth.value = 0;
    stats.value = null;
    error.value = '';
  },
);

const canSend = computed(() => props.ready && !generating.value && !mismatch.value &&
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
  if (profileIssue.value) throw new Error(profileIssue.value);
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
  if (props.fermion) {
    const budget = thinkingBudget.value;
    if (thinkingOn.value && budget !== '' && (!Number.isSafeInteger(budget) || budget < 1)) {
      throw new Error('Choose a positive whole number of thinking tokens or leave the limit blank.');
    }
    return {
      top_k: options.top_k, seed: options.seed, stop: options.stop,
      reasoning_effort: thinkingOn.value ? fermionEffort.value : 'none',
      enable_thinking: thinkingOn.value,
      thinking_budget: thinkingOn.value && budget !== '' ? budget : undefined,
    };
  }
  if (returnIds.value) options.return_token_ids = true;
  if (inspect.value) {
    if (!Number.isInteger(topLogprobs.value) || topLogprobs.value < 0 || topLogprobs.value > 20) {
      throw new Error('Choose a whole number of top candidates from 0 to 20.');
    }
    options.logprobs = true;
    options.top_logprobs = topLogprobs.value;
  }
  if (format.value) options.response_format = replyFormat(format.value, schema.value);
  return options;
}

function replySettings(options, turnTask = task.value) {
  return {
    profile: profile.value,
    options, system: options?.caption ? '' : systemText.value.trim(),
    task: deepSeek4.value ? turnTask : '',
    reminder: deepSeek4.value ? reminder.value.trim() : '',
    think: thinkingOn.value, maxTokens: maxTokens.value, temperature: temperature.value, topP: topP.value,
    textHistory: props.audioChat, noRepeatNgram: fullSampling.value ? noRepeatNgram.value : 0,
    tools: props.toolsAvailable && !restrictedChat.value && useTools.value,
    toolChoice: props.native && toolChoice.value,
  };
}

// Counting is explicit. Do not read an attachment or send a draft while
// the user types. The tokenizer accepts only text-only chat histories.
const countAvailable = computed(() => props.native && props.ready && fullSampling.value && !generating.value &&
  !edit.value && !attachments.value.length && !messages.value.some(m => m.media?.length));
const counting = ref(false);
const counted = ref(null);
const countError = ref('');
const remaining = computed(() => counted.value?.max_model_len ? counted.value.max_model_len - counted.value.count : null);
let countRequest;
function resetCount() {
  countRequest?.abort();
  countRequest = null;
  counted.value = null;
  countError.value = '';
  counting.value = false;
}
watch([() => props.session, profile, countAvailable, draft, systemText, task, reminder, thinkingOn, effort, budget, history, useTools, toolChoice,
  () => props.toolsAvailable, maxTokens, format, schema, () => messages.value.length], resetCount);
onDeactivated(resetCount);
onBeforeUnmount(resetCount);

async function checkContext() {
  if (!countAvailable.value || !draft.value.trim() || counting.value) return;
  resetCount();
  counting.value = true;
  countRequest = new AbortController();
  const { signal } = countRequest;
  try {
    const settings = replySettings(nativeOptions([], false));
    const { count, max_model_len } = await props.session.count(draft.value.trim(), settings, signal);
    if (!signal.aborted) counted.value = { count, max_model_len };
  } catch (e) {
    if (!signal.aborted) countError.value = e.message;
  } finally {
    if (!signal.aborted) counting.value = false;
  }
}

async function send() {
  if (!canSend.value || edit.value) return;
  await submit(draft.value.trim());
}

// Repeated prompt snapshots grow quadratically with the number of
// turns. Keep the most recent complete turn and up to 2M IDs in total.
function attachIds(reply, rounds) {
  reply.rounds = markRaw(rounds);
  let remaining = 2 * 1024 * 1024;
  for (let i = messages.value.length - 1; i >= 0; --i) {
    const m = messages.value[i];
    if (!m.rounds?.length) continue;
    for (const r of m.rounds) remaining -= r.prompt.length + r.reply.length;
    if (remaining < 0 && m !== reply) {
      delete m.rounds;
      m.idsReleased = true;
    }
  }
}

async function submit(text, index = null) {
  const session = props.session;
  const original = index == null ? null : messages.value[index];
  if (!session || generating.value || !props.ready || (original && original.role !== 'user')) return;
  const media = original?.media ?? attachments.value;
  if (!text && !media.length) return;
  const captioning = original?.caption ?? caption.value;
  const useDetail = original?.detail ?? (canCrop.value && detail.value && media.some(m => m.kind === 'image'));
  const tokenLimit = original ? original.imageTokens : (canBudget.value && imageTokens.value || undefined);
  const turnTask = deepSeek4.value ? (original ? edit.value?.task ?? original.task : task.value) : '';
  const from = original?.from ?? session.checkpoint?.();
  let options;
  try {
    if (props.native) options = nativeOptions(media, captioning);
  } catch (e) {
    error.value = e.message;
    return;
  }
  const current = () => !disposed && props.session === session;
  const restore = original && session.captureHistory();
  if (original) {
    replacing = messages.value.splice(index);
    edit.value = null;
  } else {
    draft.value = '';
    attachments.value = [];
    task.value = '';
  }
  follow.value = true;
  error.value = '';
  stage.value = '';
  generating.value = true;
  messages.value.push({ role: 'user', text, media, from, task: turnTask, caption: captioning, detail: useDetail, imageTokens: tokenLimit });
  messages.value.push({ role: 'model', text: '', thinking: '' });
  let reply = messages.value[messages.value.length - 1];
  await scrollDown();
  if (!current()) return;
  const rounds = [];
  const episodes = [];
  let n = 0;
  try {
    const st = await session.send(
      text,
      { ...replySettings(options, turnTask), from, images: media, detail: useDetail, imageTokens: tokenLimit },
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
        onIds(ids) {
          if (current()) rounds.push(ids);
        },
        onEpisode(id) {
          if (current()) episodes.push(id);
        },
        onLogprobs(entries) {
          if (current()) reply.logprobs = markRaw(entries);
        },
        async onTool(c) {
          if (!current()) return 'Stopped';
          // A single reply may call multiple tools. Remove its empty
          // placeholder once, keeping every call and its result.
          const placeholder = messages.value.indexOf(reply);
          if (placeholder >= 0 && !reply.text.trim() && !reply.thinking) messages.value.splice(placeholder, 1);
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
      if (st.committed) discardAlternative();
      if (replacing) {
        if (replacing.some(m => m.stats?.committed)) {
          alternative.value = { index, turns: replacing, stats: stats.value, restore, original: true };
        } else releaseMedia(replacing.slice(1));
        replacing = null;
      }
      if (options?.return_token_ids && !st.stopped) attachIds(reply, rounds);
      if (episodes.length) reply.episodes = episodes;
      stats.value = st;
      reply.stats = st;
    }
    const cache = st.cachedTokens == null ? '' : ` (${st.cachedTokens} cached)`;
    const speed = st.decode ? ` at ${st.decode.toFixed(1)} tok/s` : '';
    const prefill = st.prefill ? ` at ${st.prefill.toFixed(1)} tok/s` : '';
    props.log(`[prefill ${st.promptTokens} tok${cache}${prefill} | decode ${st.tokens} tok${speed}]`);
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

function switchVersion() {
  const other = alternative.value;
  if (!other || generating.value || edit.value || !props.session) return;
  resetCount();
  const { index } = other;
  alternative.value = {
    index, turns: messages.value.slice(index), stats: stats.value,
    restore: props.session.captureHistory(), original: !other.original,
  };
  other.restore();
  messages.value = [...messages.value.slice(0, index), ...other.turns];
  stats.value = other.stats;
  error.value = '';
  jumpToEnd();
}

function discardAlternative() {
  // Both versions share the first user message's attachment URLs.
  if (alternative.value) releaseMedia(alternative.value.turns.slice(1));
  alternative.value = null;
}

function stop() {
  props.session?.stop();
}

function newConversation() {
  if (!props.session || generating.value) return;
  props.session.reset();
  profile.value = null;
  task.value = reminder.value = '';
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

function releaseMedia(list) {
  for (const m of list) m.media?.forEach(a => releaseUrl(a.url));
}

function releaseMessages() {
  discardAlternative();
  releaseMedia(messages.value);
  if (replacing) releaseMedia(replacing.slice(1));
  replacing = null;
  edit.value = null;
}

function removeAttachment(index) {
  attachmentError.value = '';
  const [a] = attachments.value.splice(index, 1);
  releaseUrl(a.url);
}

let disposed = false;
onDeactivated(() => {
  dragDepth.value = 0;
  transcript.value?.querySelectorAll('audio, video').forEach(el => el.pause());
});
onBeforeUnmount(() => {
  disposed = true;
  releaseMessages();
  attachments.value.forEach((a) => releaseUrl(a.url));
  if (generating.value) stop();
});

// Keep the original file and a cheap preview. Only read or upload bytes on
// send, using the transport selected then, under that turn's abort signal.
function attach(files) {
  attachmentError.value = '';
  for (const input of files) {
    const file = !input.file_id && mediaKinds.value.includes('text') ? textFile(input) : input;
    const kind = file.type.split('/')[0];
    if (!canAttach.value || !mediaKinds.value.includes(kind)) {
      attachmentError.value = `${file.name} is not supported by ${props.modelName || 'this model'}.`;
    } else if (props.audioChat && attachments.value.length) {
      attachmentError.value = 'Remove the current recording before adding another.';
    } else {
      attachments.value.push({ file, kind, name: file.name, url: kind === 'text' ? '' : mediaUrl(file) });
    }
  }
  composer.value?.focus();
}
function drag(e) {
  if (!props.native || !e.dataTransfer?.types.includes('Files')) return;
  e.preventDefault();
  if (e.type === 'dragenter') dragDepth.value++;
  if (e.type === 'dragleave') dragDepth.value = Math.max(0, dragDepth.value - 1);
  if (e.type === 'drop') {
    dragDepth.value = 0;
    attach(e.dataTransfer.files);
  }
}
function paste(e) {
  if (!props.native || !e.clipboardData?.files.length) return;
  e.preventDefault();
  attach(e.clipboardData.files);
}

function resetSystem() {
  editedSystem.value = false;
  systemText.value = props.system;
  emit('reset-system');
}
function onToolsChange() {
  toolChoice.value = '';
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
      <ChatProfile v-if="learning" :key="modelName" :model="modelName" :profile="profile"
        :locked="generating || !!messages.length" @change="profile = $event" />

      <section v-if="stats" aria-labelledby="speed-h">
        <h2 id="speed-h">Last reply</h2>
        <dl class="speed">
          <dt>Prompt</dt>
          <dd v-if="!native">{{ stats.promptTokens }} tokens at {{ stats.prefill.toFixed(0) }} per second</dd>
          <dd v-else>{{ stats.promptTokens || '—' }}<template v-if="stats.promptTokens"> tokens<template v-if="stats.cachedTokens != null"> · {{ stats.cachedTokens }} cached</template></template></dd>
          <template v-if="native && stats.prefill && stats.firstTokenMs != null">
            <dt>Prefill</dt>
            <dd title="New prompt tokens divided by time to first token, including upload and network time.">{{ stats.prefill.toFixed(0) }} new tokens/s</dd>
          </template>
          <dt>Reply</dt>
          <dd>{{ stats.tokens }} {{ stats.tokens === 1 ? 'token' : 'tokens' }}<template v-if="stats.decode"> at {{ stats.decode.toFixed(1) }} per second</template>{{ stats.stopped ? ', stopped' : '' }}</dd>
        </dl>
      </section>

      <details class="more" :open="native">
        <summary>Settings</summary>
        <label class="inline">Temperature <input v-model.number="temperature" class="num" type="number" min="0" max="2" step="0.1" /></label>
        <label v-if="native" class="inline">Top-p <input v-model.number="topP" class="num" type="number" min="0.05" max="1" step="0.05" /></label>
        <label v-if="fullSampling" class="inline" title="No run of this many tokens appears twice in the conversation (0: off)">No repeated runs of <input v-model.number="noRepeatNgram" class="num" type="number" min="0" max="64" step="1" /> tokens</label>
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
          <template v-if="fermion && thinkingOn">
            <label class="inline">Reasoning effort
              <select v-model="fermionEffort">
                <option v-for="level in ['low', 'medium', 'high']" :key="level">{{ level }}</option>
              </select>
            </label>
            <label class="inline">Thinking tokens
              <input type="number" class="num" min="1" step="1" placeholder="default" v-model="thinkingBudget" />
            </label>
          </template>
          <label v-else-if="native && thinkingOn" class="inline">Reasoning effort
            <select v-model="effort">
              <option v-for="level in ['minimal', 'low', 'medium', 'high', 'xhigh', 'max']" :key="level">{{ level }}</option>
              <option value="budget">Custom</option>
            </select>
          </label>
          <label v-if="native && !fermion && thinkingOn && effort === 'budget'" class="inline">Budget (1–100) <input type="number" class="num" min="1" max="100" v-model="budget" /></label>
          <label v-if="toolsAvailable" class="inline"><input v-model="useTools" type="checkbox" @change="onToolsChange" /> Let the model use tools</label>
          <p v-if="toolsAvailable" class="hint">It can read the date and time, and run JavaScript in a sandboxed worker of this page with no network or storage access.</p>
          <template v-if="native && toolsAvailable && useTools">
            <label class="block">First tool per turn
              <select v-model="toolChoice" class="field">
                <option value="">Automatic</option>
                <option value="required">Require either tool</option>
                <option value="get_datetime">Require date and time</option>
                <option value="run_javascript">Require JavaScript</option>
              </select>
            </label>
            <p v-if="toolChoice" class="hint">Each message starts with a tool call. After the first call the model can answer or use more tools.</p>
          </template>
        </template>
        <label v-if="!audioChat || !caption" class="block">System prompt
          <textarea v-model="systemText" @input="editedSystem = true" class="sys" rows="7" spellcheck="false" aria-label="System prompt"></textarea>
        </label>
        <p class="hint">
          {{ audioChat && caption ? 'Caption mode skips the system prompt.' : native ? 'Sent with every message.' : 'Applies from the next conversation.' }}
          <button class="link" type="button" :disabled="!session" @click="resetSystem">Reset</button>
        </p>
      </details>

      <details v-if="deepSeek4" class="more">
        <summary>DeepSeek tasks and reminder</summary>
        <label class="block">Task for next message
          <select class="field" v-model="task">
            <option value="">Normal reply</option>
            <option v-for="(name, key) in tasks" :value="key" :key="key">{{ name }}</option>
          </select>
        </label>
        <p class="hint">Ask the model for a decision or search terms. This page never searches the web or opens the URLs.</p>
        <p v-if="task && useTools && toolChoice" class="hint">The task skips the required first tool call.</p>
        <label class="block">Latest reminder
          <textarea v-model="reminder" class="field" rows="3" placeholder="Optional date, place or language" />
        </label>
        <p class="hint">Sent after the system prompt on every turn. A new conversation clears it.</p>
      </details>

      <details v-if="native" class="more">
        <summary>Sampling and output</summary>
        <label class="inline">Top-k <input v-model="sampling.top_k" class="num" type="number" min="0" placeholder="default" /></label>
        <label v-if="fullSampling" class="inline">Min-p <input v-model="sampling.min_p" class="num" type="number" min="0" max="1" step="0.01" placeholder="default" /></label>
        <label v-if="fullSampling" class="inline">Repetition penalty <input v-model="sampling.repetition_penalty" class="num" type="number" min="0.01" step="0.05" placeholder="default" /></label>
        <label class="inline">Seed <input v-model="sampling.seed" class="num" type="number" placeholder="random" /></label>
        <label class="block">Stop sequences, one per line<textarea v-model="stops" class="field" rows="2"></textarea></label>
        <template v-if="fullSampling">
          <label class="inline"><input v-model="returnIds" type="checkbox" /> Show prompt and reply token IDs</label>
          <p v-if="returnIds" class="hint">Wait for the complete reply. This turns off streaming and includes the full prompt, even cached tokens, in each response.</p>
          <label class="inline"><input v-model="inspect" type="checkbox" /> Inspect token probabilities</label>
          <template v-if="inspect">
            <label class="inline">Top candidates per token <input v-model="topLogprobs" class="num" type="number" min="0" max="20" /></label>
            <p class="hint">Show scores for the visible reply. Use 0 for the chosen tokens alone. Requesting scores can slow generation.</p>
          </template>
        </template>
        <label v-if="fullSampling && canThink" class="block">Previous reasoning
          <select class="field" v-model="history"><option value="">Model default</option><option value="keep">Keep</option><option value="drop">Drop</option></select>
        </label>
        <ReplyFormat v-if="fullSampling" v-model:format="format" v-model:schema="schema" />
      </details>
      <slot name="after" />
    </SettingsPanel>

    <section class="chat" aria-label="Conversation" :class="{ dropping: dragDepth && canAttach }"
      @dragenter="drag" @dragover="drag" @dragleave="drag" @drop="drag">
      <div ref="transcript" class="transcript" @scroll.passive="followScroll" aria-live="polite">
        <div v-if="!messages.length && ready && native" class="welcome">
          <h2>{{ modelName }}</h2>
          <p v-if="audioChat && caption">Attach one recording to generate a caption.</p>
          <p v-else-if="canAttach">Start with a message. You can also drop or paste {{ mediaNames }} here.</p>
          <p v-else>Type a message or choose a starting point.</p>
          <div v-if="!draft && !mismatch && starters.length" class="actions">
            <button v-for="[label, text] of starters" :key="label" type="button" class="quiet" @click="startWith(text)">{{ label }}</button>
          </div>
        </div>
        <p v-else-if="!messages.length" class="empty">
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
                <button v-if="compare && m.text && !m.media?.length" type="button" class="link" :disabled="!!store.running.compare"
                  title="Compare this message alone with two models" @click="openText('compare', m.text)">Compare</button>
              </template>
              <TextActions v-if="native && m.role === 'model' && (!generating || i !== messages.length - 1)" :text="m.text" reply />
              <CopyText v-if="m.text" :text="m.text" :label="m.role === 'user' ? 'Copy message' : 'Copy reply'" />
              <button v-if="m.role === 'model' && m.text && m.text.length <= 131072 && (!generating || i !== messages.length - 1)"
                type="button" class="link" @click="m.plain = !m.plain">{{ m.plain ? 'Formatted' : 'Plain text' }}</button>
            </div>
            <template v-if="m.role === 'user'">
              <div v-if="m.media?.length" class="media">
                <template v-for="(a, j) in m.media" :key="j">
                  <img v-if="a.kind === 'image'" :src="a.url" :alt="a.name" />
                  <audio v-else-if="a.kind === 'audio'" :src="a.url" controls></audio>
                  <video v-else-if="a.kind === 'video'" :src="a.url" controls muted></video>
                  <span v-else class="chip">Text file · <bdi>{{ a.name }}</bdi></span>
                </template>
              </div>
              <p v-if="m.task" class="hint">{{ tasks[m.task] }}</p>
              <p v-if="m.imageTokens" class="hint">{{ m.imageTokens }} tokens per image requested</p>
              <form v-if="edit?.index === i" class="edit-turn" @submit.prevent="submit(edit.text.trim(), i)">
                <label v-if="deepSeek4" class="block">Task for edited message
                  <select class="field" v-model="edit.task">
                    <option value="">Normal reply</option>
                    <option v-for="(name, key) in tasks" :value="key" :key="key">{{ name }}</option>
                  </select>
                </label>
                <textarea v-model="edit.text" class="field" rows="4" aria-label="Edit message" @keydown.esc.prevent="edit = null"></textarea>
                <p class="hint">Sending replaces the reply and later turns. You can switch back until you continue.</p>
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
                <span v-else-if="m.stats.finish === 'length'">Token limit reached</span>
                <span v-if="m.stats.cachedTokens">{{ m.stats.cachedTokens }} of {{ m.stats.promptTokens }} prompt tokens cached</span>
                <span v-if="m.stats.firstTokenMs != null">First token {{ (m.stats.firstTokenMs / 1000).toFixed(2) }} s</span>
                <span v-if="m.stats.tokens">{{ m.stats.tokens }} {{ m.stats.tokens === 1 ? 'token' : 'tokens' }}<template v-if="m.stats.decode"> · {{ m.stats.decode.toFixed(1) }} tok/s</template></span>
                <span v-if="m.stats.elapsedMs != null">{{ (m.stats.elapsedMs / 1000).toFixed(2) }} s total</span>
              </p>
              <p v-if="m.stats?.hostFallback" class="fallback">Part of this reply ran on the CPU because device memory was short. {{ m.stats.hostFallback }}</p>
              <DeepSeekTitle v-if="deepSeek4 && !generating && !edit && m.stats?.committed && i === messages.length - 1"
                :reply="m" :session="session" :settings="replySettings()" />
              <TokenProbabilities v-if="m.logprobs" :scores="m.logprobs" />
              <ChatTokenIds v-if="m.rounds" :rounds="m.rounds" :model="modelName" />
              <p v-else-if="m.idsReleased" class="hint">Older token IDs were released to save memory.</p>
              <details v-if="learning && m.episodes" class="more" :key="m.episodes[0]">
                <summary>{{ m.rating == null ? 'Rate this turn' : 'Recorded reward ' + m.rating }}</summary>
                <p v-if="m.episodes.length > 1" class="hint">This rating includes all tool rounds in this turn.</p>
                <ProfileOutcome :ids="m.episodes" @recorded="m.rating = $event[0].reward" />
              </details>
            </template>
          </article>
        </template>
        <div v-if="alternative && !generating && !edit" class="versions">
          <button type="button" class="link" @click="switchVersion">{{ alternative.original ? 'Show original' : 'Show revision' }}</button>
          <span>Continuing keeps only the version you see.</span>
        </div>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
      </div>

      <form class="composer" @submit.prevent="send">
        <div v-if="profile" class="profile row-actions wrap">
          <span>Logging to <strong>@{{ profile.name }}</strong></span>
          <button v-if="messages.length && learning" type="button" class="link"
            @click="openLearning({ model: modelName, profile: profile.name, session: profile.session })">Review conversation</button>
        </div>
        <DraftInsert v-if="native" target="chat" :draft="draft" @insert="caption = false; startWith($event)" />
        <button v-if="!follow && messages.length" type="button" class="jump quiet" @click="jumpToEnd">↓ Latest</button>
        <div v-if="deepSeek4 && task" class="row-actions wrap">
          <strong>{{ tasks[task] }}</strong>
          <button type="button" class="link" @click="task = ''">Clear task</button>
        </div>
        <div v-if="attachments.length" class="attached" aria-label="Attachments">
          <span v-for="(a, i) in attachments" :key="i" class="chip">
            <img v-if="a.kind === 'image'" :src="a.url" alt="" />
            {{ a.kind }}: {{ a.name }}
            <button type="button" class="link" :aria-label="`Remove ${a.name}`" @click="removeAttachment(i)">×</button>
          </span>
          <ImageTokens v-if="canBudget" v-model="imageTokens" />
          <label v-if="canCrop && attachments.some((a) => a.kind === 'image')" title="Include detail crops for large MiniCPM-o images or elongated Gemma 3 images. This uses more tokens.">
            <input v-model="detail" type="checkbox" /> Include detail crops
          </label>
        </div>
        <p v-if="mismatch || attachmentError" class="error" role="alert">{{ mismatch || attachmentError }}</p>
        <textarea
          ref="composer"
          v-model="draft"
          rows="2"
          :placeholder="ready || generating ? 'Message' : 'Load a model first'"
          aria-label="Message"
          :disabled="!session"
          @keydown="onKey"
          @paste="paste"
        ></textarea>
        <div class="actions">
          <button v-if="generating" type="button" class="primary" @click="stop">Stop</button>
          <button v-else type="submit" class="primary" :disabled="!canSend || !!edit">Send</button>
          <button type="button" class="quiet" :disabled="generating || (!messages.length && !profile)" @click="newConversation">New conversation</button>
          <button v-if="countAvailable && draft.trim()" type="button" class="link"
            title="Send the draft and history to the tokenizer. This may load the model."
            @click="counting ? resetCount() : checkContext()">{{ counting ? 'Cancel count' : 'Count tokens' }}</button>
          <button v-if="background && draft.trim() && !mismatch && !edit" type="button" class="link"
            title="Review this draft and its attachments without the chat history or settings"
            @click="openText('responses', draft, { model: modelName, files: attachments.map(a => a.file) })">Draft background reply</button>
          <template v-if="canAttach">
            <input ref="fileInput" class="sr-only" type="file" :accept="accepts" :multiple="!audioChat" tabindex="-1" aria-hidden="true" @change="attach($event.target.files); $event.target.value = ''" />
            <button type="button" class="quiet" :disabled="!session" :title="'Attach ' + mediaKinds.join(', ')" @click="fileInput.click()">{{ mediaKinds.length === 1 && mediaKinds[0] === 'text' ? 'Attach text…' : 'Attach…' }}</button>
            <FileSource target="chat" :accept="mediaKinds.join(',')" label="Attach temporary file" @pick="attach([$event])" />
          </template>
        </div>
        <div v-if="counted" class="context-count" role="status">
          <meter v-if="remaining != null" aria-label="Context used by prompt" :max="counted.max_model_len" :value="counted.count"></meter>
          <span>{{ counted.count.toLocaleString() }} prompt tokens<template v-if="remaining != null"> of {{ counted.max_model_len.toLocaleString() }}</template></span>
          <span v-if="remaining != null && remaining <= 0" class="error">Shorten the conversation to leave room for a reply.</span>
          <span v-else-if="remaining != null">
            {{ remaining.toLocaleString() }} available for the reply.
            <button v-if="maxTokens > remaining" type="button" class="link" @click="maxTokens = remaining">Limit reply to {{ remaining }}</button>
          </span>
        </div>
        <p v-if="countError" class="error" role="alert">{{ countError }}</p>
      </form>
    </section>
  </main>
</template>

<style scoped>
.profile { margin: 0 0 .5rem; color: var(--verdigris-deep); overflow-wrap: anywhere; }
.msg .more { margin-top: .7rem; }
.welcome { margin: clamp(.75rem, 10vh, 6rem) 0; color: var(--muted); overflow-wrap: anywhere; }
.welcome h2 { color: var(--ink); margin: 0; font: 600 1.5rem var(--display); }
.welcome p { margin: .5rem 0 1rem; }
.welcome .actions { flex-wrap: wrap; }
.dropping { outline: 2px dashed var(--verdigris); outline-offset: -4px; }
.chat .error { overflow-wrap: anywhere; }
.media audio { max-width: 100%; }
.turn-header, .metrics { display: flex; flex-wrap: wrap; align-items: baseline; gap: .2rem .8rem; }
.turn-header { margin-bottom: .35rem; font-size: .82rem; }
.turn-header .who { margin-right: auto; overflow-wrap: anywhere; }
.versions { display: flex; align-items: baseline; flex-wrap: wrap; gap: .25rem .8rem; color: var(--muted); font-size: .9rem; }
.metrics { margin: .6rem 0 0; color: var(--muted); font-size: .82rem; font-variant-numeric: tabular-nums; }
.fallback { margin: .5rem 0 0; font-size: .9rem; border-left: 3px solid var(--copper); padding-left: .7rem; overflow-wrap: anywhere; }
.composer { position: relative; }
.context-count { display: flex; flex-wrap: wrap; align-items: center; gap: 0.2rem 0.8rem; font-size: 0.88rem; }
.context-count meter { width: 6rem; max-width: 100%; }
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
  max-height: 20vh;
  overflow-y: auto;
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-bottom: 0.4rem;
}
.chip {
  max-width: 100%;
  overflow-wrap: anywhere;
  display: inline-flex;
  gap: 0.4rem;
  align-items: center;
  padding: 0.1rem 0.5rem;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--paper);
  font-size: 0.85rem;
}
.chip img { width: 2rem; height: 2rem; object-fit: cover; border-radius: 50%; }
.chat .error {
  max-width: 68ch;
}
</style>
