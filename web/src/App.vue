<script setup>
// Two backends, one app. Hosted on its own (GitHub Pages, `npm run dev`) the models run in this
// tab as WebAssembly with WebGPU (lib/oxinfer.js). Served by `oxinfer web`, /api/web/info answers
// and the page drives that machine's engine over HTTP instead (lib/api.js), with views for every
// kind of model it serves and for setting models up.
import { computed, defineAsyncComponent, h, nextTick, onBeforeUnmount, onMounted, provide, reactive, ref, shallowRef, watch } from 'vue';
import { Oxinfer, WebGpuHost, hasJspi } from './lib/oxinfer.js';
import { cachedBytes, clearCache, loadFromFolder, loadModel } from './lib/loader.js';
import { WasmChat, HttpChat } from './lib/chat.js';
import { HttpApi, detectBackend } from './lib/api.js';
import { store, setup, refresh, startPolling, modelsOf, selectModelView } from './lib/native.js';
import { systemPrompt } from './lib/tools.js';
import MediaJobScope from './components/MediaJobScope.vue';
import ChatView from './components/ChatView.vue';
import ImageStudio from './components/ImageStudio.vue';
import ModelPicker from './components/ModelPicker.vue';
import ModelsView from './components/ModelsView.vue';
import UpdateBanner from './components/UpdateBanner.vue';
import ToolFinder from './components/ToolFinder.vue';
import Appearance from './components/Appearance.vue';
import NavBar, { ALL_MODES } from './components/NavBar.vue';

// Native-only panels stay off the startup path in both editions. Hashed
// chunks are immutable, so subsequent visits use the browser cache.
function deferred(loader) {
  return defineAsyncComponent({
    loader,
    loadingComponent: () => h('p', { class: 'empty pad', role: 'status' }, 'Opening tool…'),
    errorComponent: () => h('p', { class: 'banner error', role: 'alert' },
      'Could not open this tool. Check the connection or reload the page if the server was updated.'),
  });
}
const TextTools = deferred(() => import('./components/TextTools.vue'));
const MediaJobsView = deferred(() => import('./components/MediaJobsView.vue'));
const ResponseJobs = deferred(() => import('./components/ResponseJobs.vue'));
const CompareReplies = deferred(() => import('./components/CompareReplies.vue'));
const FilesView = deferred(() => import('./components/FilesView.vue'));
const TranscribeView = deferred(() => import('./components/TranscribeView.vue'));
const SpeechRegionsView = deferred(() => import('./components/SpeechRegionsView.vue'));
const SeparateView = deferred(() => import('./components/SeparateView.vue'));
const IsolateView = deferred(() => import('./components/IsolateView.vue'));
const SpeechView = deferred(() => import('./components/SpeechView.vue'));
const VoiceView = deferred(() => import('./components/VoiceView.vue'));
const VideoView = deferred(() => import('./components/VideoView.vue'));
const DecisionView = deferred(() => import('./components/DecisionView.vue'));
const PerturbationView = deferred(() => import('./components/PerturbationView.vue'));
const VisionView = deferred(() => import('./components/VisionView.vue'));
const ComputerUseView = deferred(() => import('./components/ComputerUseView.vue'));
const SegmentView = deferred(() => import('./components/SegmentView.vue'));
const EmbedView = deferred(() => import('./components/EmbedView.vue'));
const ConnectView = deferred(() => import('./components/ConnectView.vue'));
const StatusView = deferred(() => import('./components/StatusView.vue'));
const ClusterView = deferred(() => import('./components/ClusterView.vue'));
const KeysView = deferred(() => import('./components/KeysView.vue'));
const LearningView = deferred(() => import('./components/LearningView.vue'));

const WASM_URL = `${import.meta.env.BASE_URL}oxinfer.wasm`;
const REPO = 'https://github.com/KarpelesLab/oxinfer';
const PRESET = { repo: 'Qwen/Qwen3.5-0.8B', name: 'Qwen 3.5 0.8B' };
// MLX 4-bit checkpoints the mirror carries (they load as 4-bit whatever the precision setting).
const SUGGESTIONS = ['mlx-community/gemma-4-e2b-it-4bit', 'mlx-community/Qwen3-4B-4bit', 'mlx-community/gemma-3-4b-it-4bit', 'mlx-community/gemma-4-e4b-it-4bit'];

const params = new URLSearchParams(location.search);
const auto = params.get('auto') === '1';
// The pages (`?mode=NAME`) by backend and key; NavBar.vue has their labels and groups.
const WASM_MODES = ['chat', 'image'];
const NATIVE_MODES = ALL_MODES;
// What a user key may do (the server refuses it the rest): the models that are downloaded.
const USER_MODES = NATIVE_MODES.filter((m) => ['chat', 'image', 'transcribe', 'speak', 'voice', 'isolate', 'separate', 'vad', 'video', 'embed', 'rerank', 'segment', 'computer-use', 'depth', 'ocr', 'decide', 'perturb', 'connect', 'files', 'jobs', 'text', 'compare', 'responses'].includes(m));
const mode = ref(params.get('mode') || 'chat');
// null while the backend is being detected.
const backend = ref(null);
const native = computed(() => backend.value?.native === true);
const userKey = computed(() => native.value && store.status?.role === 'user');
const modes = computed(() => (!native.value ? WASM_MODES : (userKey.value ? USER_MODES : NATIVE_MODES).filter((m) => {
  if (m === 'files' || m === 'jobs') return store.api?.files.enabled;
  if (m === 'responses') return !userKey.value || store.status?.response_storage;
  if (m === 'learning') return !!store.status?.profiles_enabled;
  return true;
})));

const connectId = ref('');
const serverAddress = location.host;
const plainHttp = location.protocol === 'http:' && !window.isSecureContext;
watch([native, () => store.info?.hostname], ([server, name]) => {
  if (server) document.title = `oxinfer on ${name || serverAddress}`;
});
provide('selectPage', setMode);
const hostLine = computed(() => {
  if (!native.value) return 'In this browser';
  const host = store.info?.hostname || serverAddress;
  const members = store.cluster?.members.length;
  return [host, members ? members + (members === 1 ? ' node' : ' nodes') : '', userKey.value ? 'User key' : ''].filter(Boolean).join(' · ');
});
function showMode(m, id = '') {
  openingFile.value = null;
  openingText.value = null;
  openingLearning.value = null;
  connectId.value = m === 'connect' ? id : '';
  mode.value = m;
}
function setMode(m, id = '') {
  if (!modes.value.includes(m) || (native.value && !access.value)) return;
  const u = new URL(location.href);
  u.searchParams.set('mode', m);
  if (native.value && mode.value !== m) history.pushState(null, '', u);
  else history.replaceState(null, '', u);
  showMode(m, id);
}

// ---- device -------------------------------------------------------------------------------------
const device = reactive({ checked: false, gpuName: '', gpu: false });
const logs = ref([]);
function log(line) {
  logs.value.push(line);
  if (logs.value.length > 400) logs.value.shift();
  if (auto) {
    console.log(line);
    fetch('/log', { method: 'POST', body: line }).catch(() => {});
  }
}

async function probeDevice() {
  if (typeof navigator !== 'undefined' && navigator.gpu) {
    try {
      const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (a) {
        const i = a.info || {};
        device.gpu = true;
        // Browsers often hide the model name; the vendor alone still says which GPU it is.
        const vendor = i.vendor ? i.vendor.charAt(0).toUpperCase() + i.vendor.slice(1) : '';
        device.gpuName = i.description || i.device || (vendor ? `${/^[AEIOU]/.test(vendor) ? 'an' : 'a'} ${vendor} GPU` : 'a GPU');
      }
    } catch {
      /* no adapter */
    }
  }
  device.checked = true;
}

const graphicsLine = computed(() => {
  if (!device.checked) return 'Checking…';
  if (device.gpu && hasJspi) return `WebGPU on ${device.gpuName}. Prompts are processed on the GPU, replies on the CPU.`;
  if (device.gpu) return 'WebGPU is here, but this browser cannot pause WebAssembly while the GPU works (JSPI), so everything runs on the CPU. Chrome 137 or newer has both.';
  return 'No WebGPU in this browser, so everything runs on the CPU.';
});

// ---- wasm model loading -------------------------------------------------------------------------
const source = ref('preset'); // 'preset' | 'custom' | 'folder'
const custom = ref(params.get('model') || '');
const folderFiles = ref(null);
const precision = ref(params.get('quant') || 'q8');
const useGpu = ref(params.get('gpu') !== '0');
const phase = ref('idle'); // idle | loading | preparing | ready
const busy = ref(false);
const error = ref('');
const progress = reactive({ file: '', index: 0, count: 0, got: 0, size: 0, phase: '' });
const modelName = ref('');
const storage = ref(0);
const chatView = ref(null);
const wasmSession = ref(null);
const toolsOn = ref(params.get('tools') !== '0');
const systemText = ref('');

let gpuHost = null;

if (params.get('model')) source.value = 'custom';

const canLoad = computed(() => {
  if (phase.value === 'loading' || phase.value === 'preparing' || busy.value) return false;
  if (source.value === 'custom') return custom.value.trim().length > 0;
  if (source.value === 'folder') return !!folderFiles.value?.length;
  return true;
});

const progressLine = computed(() => {
  const p = progress;
  if (!p.count) return 'Finding the model files…';
  const verb = p.phase === 'download' ? 'Downloading' : 'Reading';
  const amount = p.size ? `${fmtBytes(p.got)} of ${fmtBytes(p.size)}` : fmtBytes(p.got);
  return `${verb} ${p.file} (file ${p.index + 1} of ${p.count}): ${amount}`;
});
const progressFraction = computed(() => (progress.size ? progress.got / progress.size : 0));

function fmtBytes(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)} MB`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)} kB`;
  return `${n} B`;
}

function onFolder(e) {
  folderFiles.value = e.target.files;
}

const pause = () => new Promise((r) => setTimeout(r, 0));

function resetSystem() {
  systemText.value = systemPrompt({ tools: toolsOn.value, gpuName: gpuHost ? device.gpuName : '', modelName: modelName.value });
}

function onTools(on) {
  // Takes effect from the next conversation: the declarations live in its first system turn.
  toolsOn.value = on;
  resetSystem();
}

async function load() {
  error.value = '';
  phase.value = 'loading';
  Object.assign(progress, { file: '', index: 0, count: 0, got: 0, size: 0, phase: '' });
  wasmSession.value = null;
  chatView.value?.newConversation();
  try {
    if (gpuHost) gpuHost.device.destroy();
    gpuHost = useGpu.value && device.gpu && hasJspi ? await WebGpuHost.create(log) : null;
    const engine = await Oxinfer.create(WASM_URL, { gpu: gpuHost, log });
    const onProgress = (p) => Object.assign(progress, p);
    if (source.value === 'folder') {
      const first = folderFiles.value[0];
      modelName.value = first?.webkitRelativePath?.split('/')[0] || 'Local model';
      await loadFromFolder(engine, folderFiles.value, onProgress);
    } else {
      const spec = source.value === 'preset' ? PRESET.repo : custom.value;
      modelName.value = source.value === 'preset' ? PRESET.name : spec.split('/').filter(Boolean).pop();
      await loadModel(engine, spec, onProgress);
    }
    phase.value = 'preparing';
    await nextTick();
    await pause();
    engine.load('/model', precision.value);
    const s = new WasmChat(engine);
    s.setTools(toolsOn.value);
    wasmSession.value = s;
    resetSystem();
    phase.value = 'ready';
  } catch (e) {
    error.value = friendly(e);
    log(`[error] ${e.message || e}`);
    phase.value = 'idle';
  }
  storage.value = await cachedBytes();
}

function friendly(e) {
  const m = String(e?.message || e);
  if (/unreachable|out of memory|allocation/i.test(m)) {
    return 'The model did not fit in this tab’s memory. Try a smaller model, or a folder written by oxinfer --save-quantized.';
  }
  if (/Failed to fetch|NetworkError/i.test(m)) return 'The download failed. Check the connection and that the URL allows cross-origin requests.';
  return m;
}

async function forgetDownloads() {
  await clearCache();
  storage.value = await cachedBytes();
}

// ---- native ---------------------------------------------------------------------------------
const keyDraft = ref('');
const rememberKey = ref(true);
const checkingKey = ref(false);
const keyError = ref('');
const chatModel = computed({
  get: () => store.chosen.chat || '',
  set: (v) => (store.chosen.chat = v),
});
const chatModelInfo = computed(() => modelsOf('chat').find((m) => m.id === chatModel.value));
// Keep one in-memory conversation for this tab. An authentication boundary
// must discard both the visible transcript and the messages replayed over HTTP.
// Carry the file only through this navigation. Never put an ID, link or
// API key in the page URL, history state or persistent storage.
const openingFile = shallowRef(null);
provide('openingFile', openingFile);
provide('openFile', openFile);
const openingText = shallowRef(null);
const openingLearning = shallowRef(null);
provide('openLearning', filters => {
  if (!modes.value.includes('learning')) return;
  setMode('learning');
  openingLearning.value = filters;
});
provide('openingText', openingText);
provide('openText', (target, text, { files, model } = {}) => {
  if (!text || !['chat', 'speak', 'compare', 'responses'].includes(target) || !modes.value.includes(target)) return;
  setMode(target);
  openingText.value = { target, text, files, model };
});
// A chat's token IDs belong to its model's vocabulary. Transfer a
// selection only on request, in memory, without sending it to the API.
provide('openIds', (model, action, text) => {
  if (!text || !modelsOf('language').some(m => m.id === model)) return;
  store.chosen.language = model;
  setMode('text');
  openingText.value = { target: 'text', action, text };
});
function openFile({ route, file, mask, recordings }) {
  if (store.running[route.kind]) return;
  if (route.kind === 'chat' && chatModel.value && chatModel.value !== route.model.id &&
    !window.confirm('Changing the chat model will clear the conversation. Continue?')) return;
  const page = selectModelView(route.model, route.kind);
  if (!modes.value.includes(page)) return;
  setMode(page);
  // A lazy view can mount several ticks later. FileSource consumes this
  // once, and any intervening navigation cancels it.
  openingFile.value = { target: route.target, file, mask, recordings };
}
const access = computed(() => store.needKey || !store.status ? '' : store.status.role || 'local');
const httpSession = computed(() => {
  if (!native.value || !access.value || !chatModel.value) return null;
  return new HttpChat(store.api, chatModel.value);
});
watch(access, (_, old) => {
  if (!old) return;
  connectId.value = '';
  openingFile.value = null;
  openingText.value = null;
  openingLearning.value = null;
  logs.value = [];
  store.running = {};
  store.chosen = {};
  store.placed = {};
  store.catalogFilters = null;
});
// Image pipelines with their own chat interface. Capabilities also work
// for a remote model or an alias that hides the underlying checkpoint.
const imageChat = computed(() => {
  const m = chatModelInfo.value;
  if (m?.kind !== 'image') return '';
  return m.capabilities?.includes('image-edit') ? 'bagel' : 'janus';
});
const audioChat = computed(() => chatModelInfo.value?.kind === 'speech' && chatModelInfo.value?.capabilities?.includes('text'));
const nativeSystem = ref('');
const supportsTools = computed(() => {
  const caps = chatModelInfo.value?.capabilities;
  return !imageChat.value && !audioChat.value && (!caps?.length || caps.includes('tools'));
});
watch([chatModel, imageChat, audioChat, supportsTools], resetNativeSystem);

function resetNativeSystem() {
  nativeSystem.value = audioChat.value ? '' : systemPrompt({ tools: toolsOn.value && supportsTools.value, native: store.status?.platform || 'oxinfer', modelName: chatModelInfo.value?.id || '' });
}

// The unauthenticated probe can hide capabilities. Check again with the
// saved key, a key supplied in the URL fragment or a newly submitted key.
async function refreshInfo() {
  if (!store.api.key) return;
  try {
    const info = await store.api.get('api/web/info');
    if (info.oxinfer) store.info = store.api.info = backend.value.info = info;
  } catch {
    // The status request below handles invalid keys and connection errors.
  }
}

async function saveKey() {
  const key = keyDraft.value.trim();
  if (!key || checkingKey.value) return;
  keyError.value = '';
  checkingKey.value = true;
  try {
    // Keep a manually entered key in memory until the server accepts it.
    store.api.setKey(key, false);
    keyDraft.value = '';
    await refreshInfo();
    await refresh();
    if (!store.status || store.needKey) {
      store.api.setKey('');
      keyError.value = store.error || 'The server rejected that API key. Check it and try again.';
      return;
    }
    if (rememberKey.value) store.api.setKey(key);
    fitMode();
  } finally {
    checkingKey.value = false;
  }
}

// Check even a history entry that used to be valid. The key may have
// changed since then. Only the page travels through history, never an
// input, a model selection or a command to repeat an action.
function fitMode() {
  if (!native.value || !access.value) return;
  const u = new URL(location.href);
  let page = u.searchParams.get('mode');
  if (!modes.value.includes(page)) {
    page = userKey.value || modelsOf('chat').some(m => m.loaded) ? 'chat' : 'models';
    u.searchParams.set('mode', page);
    history.replaceState(null, '', u);
  }
  if (mode.value !== page) showMode(page);
}

// Status can arrive before the rest of refresh() (in particular the cluster list).
// Resolve a restricted deep link before mounting a view that loads admin data.
watch([access, modes], fitMode);
onBeforeUnmount(() => window.removeEventListener('popstate', fitMode));

function onNativeTools(on) {
  toolsOn.value = on;
  resetNativeSystem();
}

onMounted(async () => {
  backend.value = await detectBackend();
  if (native.value) {
    const api = new HttpApi(backend.value.info);
    setup(api, backend.value.info);
    window.addEventListener('popstate', fitMode);
    await refreshInfo();
    await refresh();
    startPolling();
    fitMode();
    resetNativeSystem();
    return;
  }
  if (!WASM_MODES.includes(mode.value)) mode.value = 'chat';
  await probeDevice();
  storage.value = await cachedBytes();
  if (auto) log(`[browser: ${navigator.userAgent}; jspi ${hasJspi}; webgpu ${device.gpu ? device.gpuName : 'none'}]`);
  if (auto && mode.value === 'chat') {
    await load();
    for (let i = 0; i < Number(params.get('repeat') || 1) && wasmSession.value; i++) {
      chatView.value.newConversation();
      chatView.value.draft = params.get('prompt') || 'Hello';
      await chatView.value.send();
    }
    fetch('/exit', { method: 'POST' }).catch(() => {});
  }
});
</script>

<template>
  <header class="masthead">
    <NavBar v-if="backend && (!native || (store.status && !store.needKey))" :mode="mode" :available="modes" @select="setMode">
      <template #brand>
        <div class="identity">
          <h1 class="wordmark">oxinfer</h1>
          <span :title="hostLine" class="host">{{ hostLine }}</span>
        </div>
      </template>
      <ToolFinder v-if="native" :key="access" :available="modes" @select="setMode" />
      <Appearance />
      <a class="repo" :href="REPO" aria-label="Source on GitHub" title="Source on GitHub">
        <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16"/>
        </svg>
      </a>
    </NavBar>
    <h1 v-else class="wordmark">oxinfer</h1>
    <p v-if="backend && !native" class="lede">Models run in this tab. Weights stay in this browser and your messages stay on this device.</p>
  </header>
  <UpdateBanner v-if="native && store.api && store.status && !store.needKey && !userKey" />

  <main v-if="!backend" class="layout single" aria-busy="true"><p class="empty pad">Starting…</p></main>

  <!-- ---------------------------------------------------------------- native backend -->
  <template v-else-if="native">
    <main v-if="store.needKey" class="layout single">
      <form class="keyform" @submit.prevent="saveKey" :aria-busy="checkingKey">
        <h2>This server needs an API key</h2>
        <p>Connecting to <strong>{{ serverAddress }}</strong></p>
        <p v-if="plainHttp" class="hint warn-text">HTTP sends your key and requests over the network without encryption. Use HTTPS where available.</p>
        <p class="hint">Use the key the server started with (<code>--api-key</code>) or one its admin made for you.</p>
        <label class="block">API key <input v-model="keyDraft" class="field" type="password" autocomplete="current-password" autofocus :disabled="checkingKey" @input="keyError = ''" /></label>
        <label class="inline"><input v-model="rememberKey" type="checkbox" :disabled="checkingKey" /> Remember key in this browser</label>
        <p v-if="!rememberKey" class="hint">Reloading or closing this page clears the key from oxinfer.</p>
        <p v-if="keyError" role="alert" class="error">{{ keyError }}</p>
        <button class="primary" type="submit" :disabled="checkingKey || !keyDraft.trim()">{{ checkingKey ? 'Checking…' : 'Continue' }}</button>
      </form>
    </main>
    <main v-else-if="!store.status" class="layout single" :aria-busy="!store.error">
      <p v-if="store.error" class="banner error" role="alert">{{ store.error }}</p>
      <p v-else class="empty pad">Checking access…</p>
    </main>
    <MediaJobScope v-else :key="access">
      <p v-if="store.error" class="banner error" role="alert">{{ store.error }}</p>
      <KeepAlive :key="access">
        <ChatView
          v-if="mode === 'chat'"
          :session="httpSession"
          :capabilities="chatModelInfo?.capabilities"
          :context-length="chatModelInfo?.context_length"
          :tools-available="supportsTools"
          @busy="store.running.chat = $event"
          :image-chat="imageChat"
          :audio-chat="audioChat"
          :fermion="chatModelInfo?.runtime === 'fermion'"
          :model-name="chatModel"
          :model-source="chatModelInfo?.source"
          :ready="!!chatModelInfo"
          :log="log"
          :system="nativeSystem"
          :initial-tools="toolsOn"
          native
          @reset-system="resetNativeSystem"
          @tools="onNativeTools"
        >
          <template #model>
            <ModelPicker v-model="chatModel" kind="chat" title="Chat model" @manage="setMode('models')" />
            <p v-if="store.status?.cluster" class="hint">Messages and attachments can run on other members of this cluster.</p>
          </template>
          <template #after>
            <details class="more">
              <summary>Log</summary>
              <pre class="log">{{ logs.join('\n') || 'Nothing yet.' }}</pre>
            </details>
          </template>
        </ChatView>
        <ResponseJobs v-else-if="mode === 'responses' && store.status.response_storage" @manage="setMode('models')" @busy="store.running.responseJobs = $event" />
        <CompareReplies v-else-if="mode === 'compare'" @manage="setMode('models')" @busy="store.running.compare = $event" />
        <ImageStudio v-else-if="mode === 'image'" :device="device" :log="log" native @manage="setMode('models')" @busy="store.running.image = $event" @jobs="store.running.imageJobs = $event" />
        <SpeechView v-else-if="mode === 'speak'" @manage="setMode('models')" @busy="store.running.speech = $event" />
        <SpeechRegionsView v-else-if="mode === 'vad'" @manage="setMode('models')" @busy="store.running.vad = $event" />
        <SeparateView v-else-if="mode === 'separate'" @manage="setMode('models')" @busy="store.running.separation = $event" />
        <IsolateView v-else-if="mode === 'isolate'" @manage="setMode('models')" @busy="store.running.isolation = $event" />
        <TranscribeView v-else-if="mode === 'transcribe'" @manage="setMode('models')" @busy="store.running.transcription = $event" />
        <VisionView v-else-if="mode === 'ocr'" key="ocr" kind="ocr" @manage="setMode('models')" @busy="store.running.ocr = $event" />
        <VideoView v-else-if="mode === 'video'" @manage="setMode('models')" @busy="store.running.videoJobs = $event" />
      </KeepAlive>
      <main v-if="mode === 'responses' && !store.status.response_storage" class="pane">
        <section class="stack">
          <h2>Background replies</h2>
          <p>To keep a reply running after you leave, the server needs space to store the prompt and reply in memory.</p>
          <p>Response storage is off by default. Start the server with <code>--response-store-mb 64</code> for up to 64 MiB.
            Connect directly with an API key or use a local client. A restart clears all stored replies.</p>
          <div><button type="button" class="quiet" @click="setMode('chat')">Open Chat</button></div>
        </section>
      </main>
      <ModelsView v-else-if="mode === 'models'" :key="access" @use="setMode" @connect="setMode('connect', $event)" />
      <VoiceView v-else-if="mode === 'voice'" @manage="setMode('models')" />
      <DecisionView v-else-if="mode === 'decide'" @manage="setMode('models')" />
      <PerturbationView v-else-if="mode === 'perturb'" />
      <VisionView v-else-if="mode === 'depth'" :key="mode" :kind="mode" @manage="setMode('models')" />
      <ComputerUseView v-else-if="mode === 'computer-use'" @manage="setMode('models')" />
      <SegmentView v-else-if="mode === 'segment'" @manage="setMode('models')" />
      <EmbedView v-else-if="mode === 'embed' || mode === 'rerank'" :key="mode" :rerank="mode === 'rerank'" @manage="setMode('models')" />
      <TextTools v-else-if="mode === 'text'" @manage="setMode('models')" />
      <MediaJobsView v-else-if="mode === 'jobs'" />
      <FilesView v-else-if="mode === 'files'" />
      <ConnectView v-else-if="mode === 'connect'" :initial-model="connectId" @manage="setMode('models')" />
      <StatusView v-else-if="mode === 'status'" />
      <ClusterView v-else-if="mode === 'cluster'" />
      <LearningView v-else-if="mode === 'learning' && modes.includes('learning')" :initial="openingLearning" />
      <KeysView v-else-if="mode === 'keys'" />
    </MediaJobScope>
  </template>

  <!-- ---------------------------------------------------------------- wasm in this tab -->
  <ImageStudio v-else-if="mode === 'image'" :device="device" :auto="auto" :log="log" @storage="(v) => (storage = v)" />
  <ChatView
    v-else
    ref="chatView"
    :session="wasmSession"
    :model-name="modelName"
    :ready="phase === 'ready'"
    :log="log"
    :auto="auto"
    :system="systemText"
    :initial-draft="params.get('prompt') || ''"
    :initial-temperature="Number(params.get('temp') ?? 0.7)"
    :initial-max-tokens="Number(params.get('max') || 512)"
    :initial-tools="toolsOn"
    @busy="(b) => (busy = b)"
    @reset-system="resetSystem"
    @tools="onTools"
  >
    <template #model>
      <section aria-labelledby="model-h">
        <h2 id="model-h">Model</h2>
        <fieldset class="choices" :disabled="phase === 'loading' || phase === 'preparing' || busy">
          <legend class="sr-only">Where the model comes from</legend>
          <label class="choice">
            <input v-model="source" type="radio" value="preset" />
            <span>
              <strong>Qwen 3.5 0.8B</strong>
              <small>1.8 GB from Hugging Face, made 8-bit in the browser. Works on any recent browser.</small>
            </span>
          </label>
          <label class="choice">
            <input v-model="source" type="radio" value="custom" />
            <span>
              <strong>Another model</strong>
              <small>A repo id, from the ATOnline mirror when it has the model and Hugging Face otherwise (MLX 4-bit repos work too), or a URL to a model folder.</small>
            </span>
          </label>
          <input
            v-if="source === 'custom'"
            v-model="custom"
            class="field"
            type="text"
            placeholder="org/name, https://… or ./folder"
            aria-label="Repo id or folder URL"
            list="model-suggestions"
            spellcheck="false"
          />
          <datalist id="model-suggestions">
            <option v-for="m in SUGGESTIONS" :key="m" :value="m"></option>
          </datalist>
          <label class="choice">
            <input v-model="source" type="radio" value="folder" />
            <span>
              <strong>A folder on this computer</strong>
              <small>A model folder, such as an MLX download or one written by <code>oxinfer --save-quantized</code>.</small>
            </span>
          </label>
          <input v-if="source === 'folder'" class="field" type="file" webkitdirectory directory multiple aria-label="Model folder" @change="onFolder" />
        </fieldset>

        <div class="row">
          <label class="inline">
            Precision
            <select v-model="precision" :disabled="phase === 'loading' || phase === 'preparing' || busy">
              <option value="q8">8-bit</option>
              <option value="q4">4-bit</option>
              <option value="bf16">16-bit</option>
            </select>
          </label>
          <label v-if="device.gpu && hasJspi" class="inline"><input v-model="useGpu" type="checkbox" /> Use the GPU</label>
        </div>
        <p class="hint">Precision applies to original checkpoints. MLX models and folders from <code>--save-quantized</code> keep their own.</p>

        <button class="primary" type="button" :disabled="!canLoad" @click="load">
          {{ phase === 'ready' ? 'Load again' : 'Load model' }}
        </button>

        <div v-if="phase === 'loading'" class="progress" role="status">
          <div class="bar"><div class="fill" :style="{ width: `${(progressFraction * 100).toFixed(1)}%` }"></div></div>
          <p>{{ progressLine }}</p>
        </div>
        <p v-else-if="phase === 'preparing'" class="status" role="status">Preparing the weights. The page may not respond for a few seconds.</p>
        <p v-else-if="phase === 'ready'" class="status ready" role="status">{{ modelName }} is ready.</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
      </section>

      <section aria-labelledby="device-h">
        <h2 id="device-h">This device</h2>
        <p class="device">{{ graphicsLine }}</p>
        <p class="device">The browser build uses one CPU thread with SIMD, so replies are slower than the native app.</p>
      </section>
    </template>
    <template #after>
      <details class="more">
        <summary>Log</summary>
        <pre class="log">{{ logs.join('\n') || 'Nothing yet.' }}</pre>
      </details>

      <p v-if="storage > 1e6" class="hint">
        Downloaded models use {{ fmtBytes(storage) }} of this browser’s storage.
        <button class="link" type="button" @click="forgetDownloads">Delete them</button>
      </p>
    </template>
  </ChatView>
</template>

<style scoped>
.masthead {
  padding: .7rem clamp(1rem, 2.6vw, 2rem);
  border-bottom: 1px solid var(--line);
  background: var(--surface);
}
.identity { display: flex; flex-wrap: wrap; gap: .15rem .85rem; align-items: center; min-width: 0; }
.wordmark {
  margin: 0;
  font-family: var(--display);
  font-size: 2.15rem;
  font-weight: 760;
  font-stretch: 80%;
  letter-spacing: -.04em;
  line-height: 1;
  color: var(--verdigris-deep);
}
.host { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: .83rem; color: var(--muted); }
.host::before { content: ''; display: inline-block; width: .48rem; height: .48rem; margin-right: .4rem; border-radius: 50%; background: var(--verdigris); vertical-align: .1rem; }
.lede { margin: .55rem 0 0; font-size: .9rem; color: var(--muted); }
.repo { display: grid; place-items: center; width: 2.2rem; height: 2.2rem; border-radius: .5rem; color: var(--muted); }
.repo:hover { background: var(--paper); color: var(--ink); }
@media (max-width: 620px) {
  .masthead { padding-inline: .75rem; }
  .wordmark { font-size: 1.85rem; }
  .host { flex-basis: 100%; }
}
.single {
  grid-template-columns: 1fr;
}
.pad {
  padding: 0 clamp(1rem, 4vw, 3rem);
}
.keyform {
  min-width: 0;
  overflow-wrap: anywhere;
  max-width: 28rem;
  padding: 2rem clamp(1rem, 4vw, 3rem);
}
.banner {
  margin: 0;
  padding: 0.5rem clamp(1rem, 4vw, 2.5rem);
  border-bottom: 1px solid var(--line);
  background: var(--surface);
}

</style>
