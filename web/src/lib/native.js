// Shared state of the native mode: the backend's status (models, downloads, disk), refreshed by
// polling while the page is open, and helpers the views share.
import { computed, reactive } from 'vue';
import { ApiError } from './api.js';

export const store = reactive({
  api: null,
  info: null,
  status: null,
  error: '',
  needKey: false,
  // Model chosen per kind (chat, embedding, rerank, image, transcription, speech), by id.
  chosen: {},
  // Preserve browsing choices across tool switches, only for this access scope.
  catalogFilters: null,
  // Native views kept alive while browsing another tool. Keys match the
  // picker kinds. A new access scope clears both selections and activity.
  running: {},
  embedAudio: false,
  // In a cluster with other members: its models, members and downloads (GET /v1/cluster/models).
  // Null otherwise, and every view is then about this computer alone.
  cluster: null,
  // Where the last load by hand of a model went, by id: one line.
  placed: {},
});

const MOVING = ['queued', 'waiting', 'downloading', 'loading'];

let timer = null;
let fast = false;
let refreshing = false;
let revision = 0;

export function setup(api, info) {
  store.api = api;
  store.info = info;
}

export async function refresh() {
  if (!store.api) return;
  const id = ++revision;
  refreshing = true;
  try {
    await readStatus(store.api, id);
  } finally {
    if (id === revision) refreshing = false;
  }
}

async function readStatus(api, id) {
  const key = api.key;
  const current = () => id === revision && api === store.api && key === api.key;
  try {
    const status = await api.status();
    if (!current()) return;
    if (store.status?.role !== status.role) store.cluster = null;
    store.status = status;
    store.error = '';
    store.needKey = false;
  } catch (e) {
    if (!current()) return;
    if (e instanceof ApiError && e.status === 401) {
      store.needKey = true;
      store.status = store.cluster = null;
    } else store.error = `The oxinfer server does not answer (${e.message}).`;
    return;
  }
  if (store.status?.cluster > 0) {
    try {
      const cluster = await api.clusterModels();
      if (!current()) return;
      store.cluster = cluster;
    } catch (e) {
      if (!current()) return;
      if (e.status === 401 || e.status === 403) store.cluster = null;
    }
  } else {
    store.cluster = null;
  }
  // Faster while something moves.
  const moving = !!(
    store.status?.models?.some((m) => MOVING.includes(m.state)) ||
    store.status?.downloads?.some(cacheJobRunning) ||
    store.cluster?.models?.some((m) => m.loading?.length) ||
    store.cluster?.downloads?.some(cacheJobRunning)
  );
  if (moving !== fast) {
    fast = moving;
    startPolling();
  }
}

export function startPolling() {
  clearInterval(timer);
  // A slow or unreachable cluster must not accumulate overlapping polls.
  timer = setInterval(poll, fast ? 700 : 3000);
  document.addEventListener('visibilitychange', poll);
}

function poll() {
  if (!refreshing && !store.needKey && !document.hidden) refresh();
}

// The Unlimited models use chat completions but each request is an
// independent document. Keep them out of OCRia's /v1/ocr pipeline.
export function documentKind(m) {
  if (!m || m.component || (m.kind && m.kind !== 'chat')) return '';
  const runtime = m.runtime || m.cluster?.runtime;
  if (runtime) return runtime === 'unlimited-ocr' ? 'pages' : runtime === 'unlimited-svg' ? 'svg' : '';
  // Older servers, cache entries and catalog models have no runtime.
  for (const spec of [m.source, m.model, m.id, ...(m.specs || [])]) {
    if (typeof spec !== 'string') continue;
    const repo = spec.split(':')[0].replace(/\/+$/, '').toLowerCase();
    if (repo === 'baidu/unlimited-ocr-2') return 'pages';
    if (repo === 'baidu/unlimited-svg') return 'svg';
  }
  return '';
}

/// Whether a model (or a cache entry) of `kind` serves the views of `want`: chat, embedding, rerank,
/// image, transcription, speech (text to speech: the speech models but Haru, and LFM3-Omni),
/// voice (spoken replies: LFM3-Omni and Haru), video.
export function serves(m, want) {
  if (m.component) return false;
  const kind = m.kind || 'chat';
  const has = (cap) => Array.isArray(m.capabilities) && m.capabilities.includes(cap);
  const decisions = m.systemone === true || (has('decisions') && !has('text'));
  if (want === 'decision') return decisions || has('decisions');
  if (want === 'ocr') return kind === 'ocr' || !!documentKind(m);
  if (want === 'image' && has('text-to-image')) return true;
  if (want === 'chat' && (kind === 'image' || kind === 'speech') && has('text')) return true;
  if (want === 'transcription' && kind === 'speech' && has('speech-to-text')) return true;
  if (want === 'responses') return !!store.status?.response_storage && !m.remote && serves(m, 'language');
  if (want === 'language') return kind === 'chat' && !decisions && m.runtime !== 'fermion';
  if (want === 'chat' && decisions) return false;
  // GigaAM SSL only produces audio vectors. Older servers and some
  // cluster members report just the kind, so allow selection there.
  if (want === 'transcription' && has('embeddings') && !has('speech-to-text') && !has('emotion-recognition')) return false;
  if (want === 'audio_embedding') return kind === 'transcription' && (!Array.isArray(m.capabilities) || has('embeddings'));
  if (want === 'rerank') return kind === 'rerank' || kind === 'embedding';
  if (want === 'voice') return !!m.audio_out || has('speech-to-speech');
  if (want === 'speech') return (kind === 'speech' && m.audio_out !== 'haru' && !has('speech-to-speech')) || m.audio_out === 'lfm3_omni';
  return kind === want;
}

export function voiceFamily(m) {
  if (m?.audio_out) return m.audio_out;
  if (!m?.capabilities?.includes('speech-to-speech')) return '';
  return m.kind === 'speech' ? 'haru' : m.kind === 'chat' ? 'lfm3_omni' : '';
}

const PAGES = {
  chat: 'chat', decision: 'decide', voice: 'voice', image: 'image', video: 'video',
  transcription: 'transcribe', speech: 'speak', isolation: 'isolate', separation: 'separate', vad: 'vad', embedding: 'embed',
  'computer-use': 'computer-use', language: 'text', responses: 'responses',
  audio_embedding: 'embed', rerank: 'rerank', segmentation: 'segment', depth: 'depth', ocr: 'ocr',
};

export function viewKind(m) {
  if (m.component) return null;
  if (documentKind(m)) return 'ocr';
  if (serves(m, 'decision') && !serves(m, 'chat')) return 'decision';
  if (serves(m, 'voice') && !serves(m, 'speech') && m.kind === 'speech') return 'voice';
  if (m.kind === 'transcription' && !serves(m, 'transcription')) return 'audio_embedding';
  return m.kind || 'chat';
}

// Expose the same destinations as the pickers. Match the abilities of a
// single destination, so "clone" on an omni model opens Speak, not Chat.
const TOOLS = {
  chat: ['Chat', 'conversation questions', { 'image-input': 'images vision', 'audio-input': 'audio', 'video-input': 'video', tools: 'tools', thinking: 'reasoning' }],
  decision: ['Decisions', 'choices scores classify', { choice: 'choice', 'image-input': 'images', 'video-input': 'video' }],
  responses: ['Background replies', 'response storage jobs tasks queue text files', { 'image-input': 'images vision', 'audio-input': 'audio', 'video-input': 'video' }],
  language: ['Text tools', 'tokenize detokenize tokens complete completion prompts'],
  voice: ['Voice chat', 'speech to speech recording', { 'voice-cloning': 'clone a voice', 'image-input': 'images vision' }],
  image: ['Images', 'image', {
    'text-to-image': 'generate', 'image-to-image': 'transform', 'image-edit': 'edit', inpainting: 'inpaint mask',
    control: 'control', 'layer-decomposition': 'separate layers RGBA', upscaling: 'upscale resolution', 'size-conditioning': 'SDXL framing',
    'hires-fix': 'Hires fix', 'clip-skip': 'CLIP skip',
  }],
  video: ['Video', 'movie', { 'text-to-video': 'generate', 'image-to-video': 'image frames', 'audio-input': 'audio', 'video-input': 'video references' }],
  transcription: ['Transcribe', 'speech to text', {
    translation: 'translate', 'emotion-recognition': 'emotion classification',
    'language-detection': 'identify spoken languages', 'audio-question-answering': 'ask about recordings',
  }],
  speech: ['Speak', 'text to speech TTS', { 'voice-cloning': 'clone a voice', 'text-to-audio': 'generate sounds' }],
  vad: ['Speech regions', 'voice activity detection vad speech silence timing clips chunks gigaam'],
  separation: ['Separate', 'source separation audio music stems vocals drums bass instruments demucs'],
  isolation: ['Isolate', 'voice isolation remove noise background'],
  embedding: ['Embed', 'embeddings text vectors similarity'],
  audio_embedding: ['Audio embeddings', 'audio vectors'],
  rerank: ['Rerank', 'sort documents by relevance'],
  segmentation: ['Segment', 'segmentation objects masks'],
  depth: ['Depth', 'estimation maps 3D scenes panorama', { 'video-input': 'video' }],
  ocr: ['OCR', 'extract text from images'],
  'computer-use': ['Computer use', 'screenshot propose actions'],
};

export function modelTools(m) {
  const first = viewKind(m);
  const tools = [];
  for (const [kind, [label, hint, optional]] of Object.entries(TOOLS)) {
    if (!serves(m, kind)) continue;
    if (kind === 'audio_embedding' && !m.capabilities?.includes('embeddings') && !/gigaam/i.test(m.source || m.id)) continue;
    const caps = (m.capabilities || []).filter((c) => optional?.[c]);
    const extras = caps.map((c) => optional[c]);
    if (kind === 'image' && m.world_mode) extras.push('panorama');
    if (kind === 'image' && (m.lora_ids?.length || m.cluster?.lora_ids?.length)) extras.push('LoRA');
    if (kind === 'chat' && m.kind === 'speech') extras.push('captions');
    let title = kind === 'transcription' && caps.includes('emotion-recognition') ? 'Recognize emotion' : label;
    if (kind === 'ocr' && documentKind(m) === 'svg') title = 'Redraw as SVG';
    if (kind === 'ocr' && documentKind(m) === 'pages') title = 'Document OCR';
    const tool = { kind, page: PAGES[kind], label: title, hint: extras.join(' · '), terms: [title, hint, ...caps, ...extras].join(' ') };
    if (kind === first) tools.unshift(tool);
    else tools.push(tool);
  }
  return tools;
}

export function selectModelView(m, kind = viewKind(m)) {
  if (!kind || !serves(m, kind)) return null;
  const page = PAGES[kind];
  if (!page) return null;
  if (store.running[kind] && m.id !== store.chosen[kind] &&
      !window.confirm('Changing the model will stop its current request. Continue?')) return null;
  if (m.id) store.chosen[kind] = m.id;
  if (page === 'embed') store.embedAudio = kind === 'audio_embedding';
  return page;
}

// The server lists loadable checkpoints separately from files. In a
// pipeline the GGUFs can be components of one model, while a collection
// of standalone quants has a separate size and spec for each one.
export function cachedCheckpoints(entries, kind, listed) {
  const out = [];
  for (const e of entries) {
    if (!e.usable || !serves(e, kind)) continue;
    const sizes = new Map(e.checkpoints?.map((c) => [c.model, c.bytes]));
    for (const spec of e.specs) {
      if (!listed.has(spec)) out.push({ spec, bytes: sizes.get(spec) ?? e.bytes });
    }
  }
  return out;
}

/// The models of the backend that serve `kind` (see `serves`). In a cluster: also the models
/// of the other members that a request can name (listed there, or in a cache), each with the
/// cluster's entry for it (`cluster`), those of other members marked `remote`.
export function modelsOf(kind) {
  return allModels().filter((m) => serves(m, kind));
}

/// This server's models and, in a cluster, the other members' (see `modelsOf`).
const clusterIndex = computed(() => new Map((store.cluster?.models || []).map((m) => [m.id, m])));
const available = computed(() => {
  const local = store.status?.models || [];
  if (!store.cluster) return local;
  const ids = new Set(local.map((m) => m.id));
  const out = local.map((m) => {
    const cluster = clusterModel(m.id);
    const model = { ...m, cluster };
    // A worker may have already inspected the weights for a local catalog
    // preview. Carry the input requirements of that same advertisement.
    if (m.capabilities_source === 'catalog' && cluster?.loaded?.length &&
        cluster.kind === m.kind && cluster.capabilities_source !== 'catalog' && Array.isArray(cluster.capabilities)) {
      for (const field of ['capabilities', 'capabilities_source', 'voice_reference_text', 'transcription', 'isolation', 'sd', 'sources', 'sample_rate', 'segment', 'control_type', 'context_length', 'runtime']) {
        model[field] = cluster[field];
      }
    }
    return model;
  });
  for (const c of clusterIndex.value.values()) {
    if (c.usable && !ids.has(c.id)) out.push(remoteEntry(c));
  }
  return out;
});

export function allModels() {
  return available.value;
}

/// The cluster's entry of model `id` (null without a cluster).
export function clusterModel(id) {
  return clusterIndex.value.get(id) || null;
}

// A model of another member, in the shape of this server's own.
function remoteEntry(c) {
  const at = c.members.find((m) => m.loaded) || c.members.find((m) => MOVING.includes(m.state)) || c.members.find((m) => m.state === 'error');
  return {
    id: c.id,
    source: c.source,
    options: c.options,
    kind: c.kind,
    capabilities: c.capabilities,
    capabilities_source: c.capabilities_source,
    context_length: c.context_length,
    runtime: c.runtime,
    systemone: c.systemone,
    max_options: c.max_options,
    audio_out: c.audio_out,
    world_mode: c.world_mode,
    video_pipeline: c.video_pipeline,
    control_type: c.control_type,
    voice_reference_text: c.voice_reference_text,
    transcription: c.transcription,
    isolation: c.isolation,
    sd: c.sd,
    sources: c.sources,
    sample_rate: c.sample_rate,
    segment: c.segment,
    loaded: c.loaded.length > 0,
    busy: false,
    memory: at?.memory || 0,
    state: c.loaded.length ? 'ready' : at ? at.state : 'unloaded',
    load: at?.load || null,
    remote: true,
    cluster: c,
  };
}

function names(list) {
  return list.map((m) => (m.self ? 'this computer' : m.name)).join(' and ');
}

/// Where a model of the cluster is, in a few words (`c`: its entry in the cluster's list).
export function whereLine(c) {
  switch (c.state) {
    case 'split':
      return `split between ${c.split.front.name} and ${c.split.worker.name}`;
    case 'loaded_here':
      return c.loaded.length > 1 ? `loaded here and on ${names(c.loaded.filter((m) => !m.self))}` : 'loaded here';
    case 'loaded':
      return `loaded on ${names(c.loaded)}`;
    case 'loading':
      return `loading on ${names(c.loading)}`;
    case 'disk_here':
    case 'disk': {
      const split = c.place?.how === 'split' ? ', would be split' : '';
      if (c.state === 'disk_here') return `on this disk${split}`;
      return `${c.disk.length > 1 ? `on the disks of ${names(c.disk)}` : `on ${c.disk[0].name}'s disk`}${split}`;
    }
    default:
      return 'not downloaded';
  }
}

/// Where a load would go, as the end of a sentence: "here", "on NAME".
export function placeText(p) {
  if (!p) return '';
  const where = p.self ? 'here' : `on ${p.name}`;
  return p.how === 'split' && p.with ? `${where}, split with ${p.with.self ? 'this computer' : p.with.name}` : where;
}

// External runtimes own their weights and can serve an alias while
// oxinfer itself has no checkpoint loaded.
export function runtimeName(m) {
  if (m?.runtime === 'fermion') return 'Fermion';
  if (m?.runtime === 'skycua' || m?.kind === 'computer-use') return 'SkyCUA';
  if (m?.runtime === 'joi' || m?.video_pipeline === 'joi') return 'Joi';
  return '';
}

/// What a model's state reads as: `loadLine`, and in a cluster where the model is.
export function modelLine(m) {
  const runtime = runtimeName(m);
  if (runtime) return m.remote ? `Managed by ${runtime} on a cluster member` : `Managed by the local ${runtime} service`;
  const c = m.cluster;
  if (!c || (!m.remote && m.state !== 'unloaded')) return loadLine(m);
  const failed = c.members.find((x) => x.state === 'error');
  switch (c.state) {
    case 'split':
      return `Loaded, ${whereLine(c)}`;
    case 'loaded':
    case 'loaded_here':
      return `Loaded on ${names(c.loaded)}`;
    case 'loading': {
      const at = c.members.find((x) => MOVING.includes(x.state));
      // A user key sees the locations without per-member progress.
      if (!at) return whereLine(c);
      return `${loadLine({ state: at.state, load: at.load })} (on ${at.self ? 'this computer' : at.name})`;
    }
    default:
      if (failed) return `Could not load on ${failed.self ? 'this computer' : failed.name}: ${failed.load?.error || 'unknown error'}`;
      return `Not loaded: ${whereLine(c)}${c.place ? ` (loads ${placeText(c.place)} on first use)` : ''}`;
  }
}

/// Loads a model: on this server, or in a cluster on the member that suits it best (or
/// `member`; `proposed`: that member was the page's proposal, not the user's pick). The answer
/// says where (`member`, `why`), kept in `store.placed`.
export async function loadModel(model, { id, options, member, proposed } = {}) {
  if (!store.cluster) return store.api.load(model, { id, options });
  const r = await store.api.clusterLoad(model, { id, options, member });
  const why = proposed ? r.why.replace(/^asked for; /, '') : r.why;
  store.placed[r.id] = `${r.member.self ? 'On this computer' : `On ${r.member.name}`}: ${why}.`;
  return r;
}

/// Unloads a model: on this server, or in a cluster wherever it is loaded.
export async function unloadModel(id) {
  if (!store.cluster) return store.api.unload(id);
  delete store.placed[id];
  return store.api.clusterUnload(id);
}

export function fmtBytes(n) {
  if (n === null || n === undefined) return '?';
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)} TB`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)} MB`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)} kB`;
  return `${n} B`;
}

// Two cached quants can both round to 16 GB in a compact disk summary.
// Show enough precision to compare weights in the selectors.
export function fmtWeights(bytes) {
  if (bytes >= 1e9 && bytes < 1e12) return `${(bytes / 1e9).toFixed(2)} GB`;
  return fmtBytes(bytes);
}

export function fmtSecs(s) {
  if (s === null || s === undefined || !Number.isFinite(s)) return '';
  s = Math.round(s);
  if (s >= 3600) return `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, '0')} min`;
  if (s >= 60) return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, '0')} s`;
  return `${s} s`;
}

export function fmtAgo(t) {
  if (!t) return 'never';
  const d = Date.now() / 1e3 - t;
  if (d < 60) return 'just now';
  if (d < 3600) return `${Math.floor(d / 60)} min ago`;
  if (d < 86400) return `${Math.floor(d / 3600)} h ago`;
  if (d < 86400 * 60) return `${Math.floor(d / 86400)} days ago`;
  return new Date(t * 1e3).toLocaleDateString();
}

/// opencode's configuration as `GET /api/web/opencode` reports it (null until asked, or when the
/// server does not offer it), with the last change's message and the actions in progress.
export const opencode = reactive({ status: null, message: '', error: '', busy: {} });
let ocAsked = 0;

/// Asks the server again (at most every 5 s unless `force`).
export async function refreshOpencode(force = false) {
  if (!store.api || (!force && Date.now() - ocAsked < 5000)) return;
  ocAsked = Date.now();
  try {
    opencode.status = await store.api.opencode();
  } catch {
    opencode.status = null;
  }
}

/// The opencode state of chat model `id`: null when opencode is not offered or the model is not
/// a listed chat model, else its row (`present`, `up_to_date`).
export function opencodeOf(id) {
  const s = opencode.status;
  if (!s?.available || !s.detected) return null;
  return s.models?.find((m) => m.id === id) || null;
}

/// Adds (or updates) or removes model `id` in opencode's configuration, as `id@profile` when a
/// profile is given.
export async function opencodeChange(id, add, profile) {
  opencode.busy[id] = true;
  opencode.error = '';
  try {
    const r = add ? await store.api.opencodeAdd(id, profile) : await store.api.opencodeRemove(id, profile);
    opencode.message = r.message || '';
  } catch (e) {
    opencode.error = e.message;
  }
  delete opencode.busy[id];
  await refreshOpencode(true);
}

/// What a model's load state reads as.
export function loadLine(m) {
  const l = m.load || {};
  switch (m.state) {
    case 'ready':
      return 'Loaded';
    case 'busy':
      return 'Loaded, working';
    case 'queued':
      return 'Starting…';
    case 'waiting':
      return 'Waiting for the model to be free…';
    case 'downloading':
      return `Downloading ${l.file || ''}${l.total ? `: ${fmtBytes(l.done)} of ${fmtBytes(l.total)}` : ''} (file ${l.index} of ${l.count})`;
    case 'loading':
      return 'Reading the weights into memory…';
    case 'error':
      return `Could not load: ${l.error || 'unknown error'}`;
    default:
      return m.loaded ? 'Loaded' : 'Not loaded (loads on first use)';
  }
}

// ---- the catalog (GET /api/web/catalog) ---------------------------------------------------------

export function catalogGroup(m) {
  if (serves(m, 'decision') && !serves(m, 'chat')) return 'decision';
  if (m.kind === 'chat' && m.capabilities?.includes('rerank')) return 'rerank';
  switch (m.kind) {
    case 'chat':
      return 'chat';
    case 'speech-to-text':
      return 'stt';
    case 'text-to-speech':
      return 'tts';
    case 'vad':
    case 'separation':
      return 'audio';
    case 'audio':
    case 'music':
    case 'depth':
    case 'ocr':
    case 'computer-use':
    case 'segmentation':
    case 'embedding':
    case 'image':
    case 'video':
      return m.kind;
    default:
      return 'other';
  }
}

// Keep the model's primary service kind when loading it. A speech model with
// several tasks can also be found in the catalog under each of those tasks.
export function catalogGroups(m) {
  const groups = new Set([catalogGroup(m)]);
  if (documentKind(m)) groups.add('ocr');
  const tasks = {
    decisions: 'decision', 'speech-to-text': 'stt', 'language-detection': 'stt', 'audio-question-answering': 'stt', 'text-to-speech': 'tts',
    'text-to-audio': 'audio', 'speech-to-speech': 'audio', 'text-to-image': 'image',
    'emotion-recognition': 'audio', 'voice-isolation': 'audio', 'source-separation': 'audio', 'voice-activity-detection': 'audio', embeddings: 'embedding',
  };
  for (const c of m.capabilities || []) {
    if (tasks[c]) groups.add(tasks[c]);
    // Some image and speech checkpoints serve chat as a secondary task.
    if (c === 'text' && (m.kind === 'text-to-speech' || m.kind === 'image')) groups.add('chat');
  }
  // Vision narrows Chat to versions that take pictures or video.
  // Image generators and decision models can take pictures too.
  if (groups.has('chat') && m.capabilities?.some(c => c === 'image-input' || c === 'video-input')) groups.add('vision');
  return [...groups];
}

export function catalogDevice(m) {
  const v = recommendedVariant(m);
  if (m.servable === false || v.runs_on === 'catalog-only') return 'external';
  if (v.runs_on === 'over-budget') return 'over-budget';
  const gpu = name => ['cuda', 'metal', 'vulkan', 'gpu'].includes(name);
  if (gpu(v.accel?.decode) || (!v.accel && v.runs_on === 'gpu')) return 'gpu';
  if (gpu(v.accel?.prefill)) return 'mixed';
  return 'cpu';
}

/// The catalog's entries by family (`family`, `family_name`: the server groups the packagings
/// of one model, its quantizations, formats and derivatives such as uncensored builds), in
/// catalog order. Each family: `{ id, name, members, packagings, derivatives, pick }`, `pick`
/// the entry the server proposes for this machine (`family_pick`), `derivatives` the members
/// with edited weights (`derivative`), `packagings` the others.
export function catalogFamilies(models, group = 'all') {
  const by = new Map();
  for (const m of models || []) {
    if (group !== 'all' && !catalogGroups(m).includes(group)) continue;
    const id = m.family || m.model;
    let f = by.get(id);
    if (!f) {
      f = { id, name: m.family_name || m.model, members: [], packagings: [], derivatives: [], pick: null };
      by.set(id, f);
    }
    f.members.push(m);
    (m.derivative ? f.derivatives : f.packagings).push(m);
    if (m.family_pick) f.pick = m;
  }
  for (const f of by.values()) f.pick ||= f.packagings[0] || f.members[0];
  return [...by.values()];
}

// A search for one repository or packaging should show that version's size and
// availability. A broader search leaves the family's hardware pick in place.
export function catalogVersion(family, query) {
  const q = query.trim().toLowerCase();
  if (!q || family.members.length < 2) return null;
  const exact = family.members.find((m) => m.model.toLowerCase() === q);
  if (exact) return exact;
  const words = q.split(/\s+/);
  const matches = family.members.filter((m) => {
    const name = [family.name, m.model, m.packaging, m.derivative].join(' ').toLowerCase();
    return words.every((w) => name.includes(w));
  });
  if (matches.length === 1) return matches[0];
  // A search can select a single GGUF repository with several quants
  // in a larger family. Keep the hardware pick if it belongs to that
  // repository, otherwise show its first curated quant.
  if (matches.length && matches.length < family.members.length) {
    const repo = matches[0].model.split(':')[0];
    if (matches.every((m) => m.model.startsWith(repo + ':'))) {
      return matches.includes(family.pick) ? family.pick : matches[0];
    }
  }
  return null;
}

/// The variant of a catalog entry it runs as here by default (the server's `recommended`).
export function recommendedVariant(m) {
  return m.variants.find((v) => v.recommended) || m.variants[0];
}

/// How a catalog entry fits this computer, as a badge: `{ rank, cls, text }`, best rank first
/// (0 on the GPU, 1 in memory, 2 streamed from disk, 3 far larger than memory, 4 short of disk
/// space, 5 not served by this server). `budgetGb`: the memory for models (the catalog's
/// `hardware.memory_budget_gb`).
export function catalogFit(m, budgetGb, v = recommendedVariant(m)) {
  if (m.kind === 'computer-use') return { rank: 5, cls: 'warn', text: 'Local service' };
  if (m.model === 'inclusionAI/GroovaMusic') return { rank: 5, cls: 'warn', text: 'Command line only' };
  if (v.runs_on === 'catalog-only') return { rank: 5, cls: 'warn', text: 'Catalog only' };
  if (m.servable === false) return { rank: 5, cls: 'warn', text: 'Command line only' };
  if (m.disk_short_gb && !m.cached) return { rank: 4, cls: 'bad', text: 'Disk short' };
  if (v.runs_on === 'over-budget') return { rank: 3, cls: 'bad', text: 'Over budget' };
  if (v.runs_on === 'streamed') {
    // (Streaming reads from storage what memory cannot hold: past a few times the memory, a
    // token takes minutes.)
    if (budgetGb && v.memory_gb > 4 * budgetGb) return { rank: 3, cls: 'bad', text: 'Too big' };
    return { rank: 2, cls: 'warn', text: 'Streams slowly' };
  }
  if (v.runs_on === 'gpu') return { rank: 0, cls: 'good', text: 'Fits on GPU' };
  return { rank: 1, cls: 'good', text: 'Fits' };
}

/// Parameters in a few characters: "360 M", "1.2 B", "35 B".
export function fmtParams(b) {
  if (!b && b !== 0) return '';
  if (b < 1) return `${Math.round(b * 1000)} M`;
  if (b >= 1000) return `${+(b / 1000).toFixed(1)} T`;
  return `${b >= 10 ? Math.round(b) : +b.toFixed(1)} B`;
}

/// Gigabytes in a few characters: "0.8 GB", "37 GB".
export function fmtGb(gb) {
  if (gb === null || gb === undefined) return '?';
  if (gb >= 1000) return `${(gb / 1000).toFixed(1)} TB`;
  if (gb < 0.1) return `${Math.max(1, Math.round(gb * 1000))} MB`;
  return `${gb >= 10 ? gb.toFixed(0) : gb.toFixed(1)} GB`;
}

// A file check uses the same progress feed as a download. It can skip
// already verified files and complete with mismatches or missing files.
export const cacheJobRunning = (job) => ['planning', 'downloading', 'verifying'].includes(job?.status);

export function cacheJobFraction(job) {
  if (!job) return 0;
  if (job.operation !== 'verify') return job.total ? Math.min(1, job.done / job.total) : 0;
  if (job.status === 'done') return 1;
  if (!job.index || !job.count) return 0;
  const file = job.files?.find((f) => f.name === job.file);
  return Math.min(1, (job.index - 1 + (file?.total ? file.done / file.total : 0)) / job.count);
}

export function verificationLine(job) {
  if (job.status === 'planning') return 'Listing files to check…';
  if (job.status === 'cancelled') return 'File check cancelled.';
  if (job.status === 'error') return job.error || 'Could not check the files.';
  const v = job.verification;
  if (!v) return job.index ? `Checking file ${job.index} of ${job.count}…` : 'Checking files…';
  return [
    v.checked && `${v.checked} checked now`,
    v.recorded && `${v.recorded} verified earlier`,
    v.wrong && `${v.wrong} mismatched`,
    v.no_hash && `${v.no_hash} without a checksum`,
    v.missing && `${v.missing} missing`,
  ].filter(Boolean).join(' · ') || 'No files to check.';
}

// Trigger a local download while the user gesture is active. Keep the
// object URL alive until the browser has picked up the file.
export function saveBlob(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
