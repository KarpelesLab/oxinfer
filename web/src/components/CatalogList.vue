<script setup>
import { writeClipboard } from '../lib/clipboard.js';
import RuntimeSetup from './RuntimeSetup.vue';
// The catalog of the Models view: one row per model (a family of catalog entries: its
// quantizations, formats and derivatives), filtered by kind, ability, fit and text, sorted, and
// expanded to pick a variant, read the note and set it up. The best variant for this machine is
// preselected (one in use or downloaded, else the server's `family_pick`).
import { computed, defineAsyncComponent, ref, toRefs, watch } from 'vue';
import { store, allModels, modelTools, runtimeName, catalogDevice, catalogGroup, catalogGroups, catalogFamilies, catalogFit, catalogVersion, recommendedVariant, fmtParams, fmtGb, fmtWeights } from '../lib/native.js';

const props = defineProps({
  catalog: { type: Object, default: null },
  error: { type: String, default: '' },
  // In a cluster: the other members whose disks have a spec (names).
  membersWith: { type: Function, default: () => [] },
});
const emit = defineEmits(['setup', 'use']);
const CatalogCompare = defineAsyncComponent(() => import('./CatalogCompare.vue'));
const comparing = ref(null);
function compare(row) {
  const first = row || shown.value[0];
  if (!first) return;
  if (row) {
    const pair = store.catalogFilters.pair;
    if (pair?.[1].model === row.m.model) pair.reverse();
    else if (pair && pair[0].model !== row.m.model) pair[0] = { model: row.m.model, precision: '' };
  }
  const second = first.members.find(m => m !== first.m) || shown.value.find(f => f !== first)?.m || first.m;
  comparing.value = { first: first.m.model, second: second.model };
}

const GROUPS = [
  ['all', 'All'],
  ['chat', 'Chat'],
  ['vision', 'Vision'],
  ['computer-use', 'Computer use'],
  ['decision', 'Decisions'],
  ['image', 'Images'],
  ['stt', 'Speech to text'],
  ['tts', 'Text to speech'],
  ['audio', 'Audio'],
  ['music', 'Music'],
  ['embedding', 'Embeddings'],
  ['rerank', 'Rerankers'],
  ['segmentation', 'Segmentation'],
  ['depth', 'Depth'],
  ['ocr', 'OCR'],
  ['video', 'Video'],
  ['other', 'Other'],
];
const KIND_LABEL = {
  chat: 'Chat',
  'computer-use': 'Computer use',
  decision: 'Decisions',
  image: 'Image',
  stt: 'Speech to text',
  tts: 'Text to speech',
  embedding: 'Embeddings',
  rerank: 'Reranker',
  video: 'Video',
  audio: 'Audio',
  music: 'Music',
  depth: 'Depth',
  segmentation: 'Segmentation',
  ocr: 'OCR',
};
// What a capability reads as on a chip ("text" goes without saying).
const CAP_LABEL = {
  'image-input': 'vision',
  'size-conditioning': 'size conditioning',
  'hires-fix': 'Hires fix',
  'clip-skip': 'CLIP skip',
  'computer-use': 'computer use',
  choice: 'choice',
  'video-input': 'video in',
  'audio-input': 'audio in',
  thinking: 'thinking',
  tools: 'tools',
  decisions: 'decisions',
  embeddings: 'embeddings',
  rerank: 'reranking',
  'text-to-image': 'text to image',
  'image-to-image': 'image to image',
  'image-edit': 'editing',
  inpainting: 'inpainting',
  control: 'control',
  'speech-to-text': 'transcribes',
  'language-detection': 'language detection',
  'audio-question-answering': 'audio questions',
  translation: 'translates',
  'text-to-speech': 'speaks',
  'text-to-audio': 'sound generation',
  'voice-cloning': 'voice cloning',
  'text-to-video': 'text to video',
  'image-to-video': 'image to video',
  'voice-isolation': 'voice isolation',
  'source-separation': 'source separation',
  'voice-activity-detection': 'speech detection',
  'text-to-music': 'text to music',
  'depth-estimation': 'depth',
  segmentation: 'segmentation',
  ocr: 'OCR',
  upscaling: 'upscaling',
  'layer-decomposition': 'RGBA layers',
  'emotion-recognition': 'emotion recognition',
  'speech-to-speech': 'speech to speech',
};
const SORTS = [
  ['recommended', 'Recommended'],
  ['name', 'Name'],
  ['size', 'Download size'],
  ['memory', 'Memory'],
  ['speed', 'Speed'],
];

// Refresh inventory on each visit. Keep only the filters and family
// choices, without caching a catalog response or an open setup dialog.
store.catalogFilters ??= {
  group: 'all', query: '', caps: [], sort: 'recommended', fitsOnly: false,
  availability: 'all', device: 'all', textOnly: false, extra: false, open: {}, chosen: {},
};
const { group, query, caps, sort, fitsOnly, availability, device, textOnly, extra } = toRefs(store.catalogFilters);
const { open, chosen } = store.catalogFilters;
const filtered = computed(() => query.value || group.value !== 'all' || caps.value.length || fitsOnly.value || availability.value !== 'all' || device.value !== 'all');

const budget = computed(() => props.catalog?.hardware?.memory_budget_gb || props.catalog?.hardware?.memory_gb || null);
const fitKnown = computed(() => !!props.catalog?.hardware?.memory_gb);
const sources = computed(() => {
  const bySource = new Map();
  for (const m of allModels()) {
    const source = m.source || m.id;
    if (m.loaded || !bySource.has(source)) bySource.set(source, m);
  }
  return bySource;
});

const states = computed(() => {
  const jobs = new Set((store.status?.downloads || []).filter((d) => d.operation !== 'verify' && (d.status === 'planning' || d.status === 'downloading')).map(d => d.model));
  const index = new Map();
  for (const m of props.catalog?.models || []) {
    const model = sources.value.get(m.model);
    const remote = props.membersWith(m.model);
    const loaded = !!(model?.loaded || model?.cluster?.loaded?.length);
    const loading = ['queued', 'waiting', 'downloading', 'loading'].includes(model?.state) || model?.cluster?.loading?.length;
    let badge;
    if (loaded) badge = { rank: 0, cls: 'good', text: 'In use' };
    else if (runtimeName(model)) badge = { rank: 1, cls: 'good', text: runtimeName(model) + ' configured' };
    else if (loading || jobs.has(m.model)) badge = { rank: 1, cls: 'warn', text: loading ? 'Loading' : 'Downloading' };
    else if (m.cached) badge = { rank: 2, cls: 'good', text: 'Downloaded' };
    else if (remote.length) badge = { rank: 3, cls: '', text: 'On ' + remote.join(', ') };
    else badge = { rank: 9, cls: '', text: '' };
    index.set(m.model, { ...badge, loaded, remote, model });
  }
  return index;
});
function stateOf(m) { return states.value.get(m.model); }

// Index the static part once. A search can combine a task and a filename,
// but they must describe the very same version, including its memory fit.
const versions = computed(() => (props.catalog?.models || []).map(m => {
  const groups = catalogGroups(m);
  return {
    m, groups,
    fit: catalogFit(m, budget.value),
    device: catalogDevice(m),
    text: [m.family_name, m.model, m.publisher, m.packaging, m.derivative, m.note,
      ...groups, ...m.capabilities.flatMap(c => [c, CAP_LABEL[c]])].join(' ').toLowerCase(),
  };
}));
const forKind = computed(() => versions.value.filter(v => group.value === 'all' || v.groups.includes(group.value)));
const counts = computed(() => {
  const byGroup = new Map();
  for (const v of versions.value) {
    if (fitsOnly.value && v.fit.rank > 1) continue;
    for (const g of ['all', ...v.groups]) {
      if (!byGroup.has(g)) byGroup.set(g, new Set());
      byGroup.get(g).add(v.m.family || v.m.model);
    }
  }
  return Object.fromEntries([...byGroup].map(([g, ids]) => [g, ids.size]));
});

const capCounts = computed(() => {
  const counts = new Map();
  for (const {m} of forKind.value) for (const c of m.capabilities) counts.set(c, (counts.get(c) || 0) + 1);
  return counts;
});
const capChoices = computed(() => Object.keys(CAP_LABEL).filter(c => caps.value.includes(c) || (capCounts.value.get(c) < forKind.value.length)));
watch(group, () => {
  textOnly.value = false;
  caps.value = caps.value.filter(c => capCounts.value.has(c));
});

const mediaInput = c => ['image-input', 'video-input', 'audio-input'].includes(c);
function toggleTextOnly() {
  if (textOnly.value) caps.value = caps.value.filter(c => !mediaInput(c));
}
function toggleCap(c) {
  if (mediaInput(c)) textOnly.value = false;
  caps.value = caps.value.includes(c) ? caps.value.filter((x) => x !== c) : [...caps.value, c];
}

function available(m) {
  switch (availability.value) {
    case 'loaded': return stateOf(m).loaded;
    case 'downloaded': return m.cached;
    case 'remote': return stateOf(m).remote.length > 0;
    case 'ready': return !!runtimeName(stateOf(m).model) || m.cached || stateOf(m).remote.length > 0 || stateOf(m).loaded;
    case 'servable': return m.servable !== false;
    default: return true;
  }
}
const matching = computed(() => {
  const words = query.value.trim().toLowerCase().split(/\s+/);
  return forKind.value.filter(v => (device.value === 'all' || device.value === v.device)
    && (!textOnly.value || !v.m.capabilities.some(mediaInput))
    && caps.value.every(c => v.m.capabilities.includes(c))
    && words.every(w => v.text.includes(w)) && available(v.m));
});
const fitting = computed(() => fitsOnly.value ? matching.value.filter(v => v.fit.rank <= 1) : matching.value);
const hidden = computed(() => matching.value.length - fitting.value.length);

function pick(f) {
  const picked = f.members.find(m => m.model === chosen[f.id]);
  if (picked) return picked;
  const match = catalogVersion(f, query.value);
  if (match) return match;
  const here = f.members.filter(m => m.servable !== false && stateOf(m).rank <= 3);
  return here.sort((a, b) => stateOf(a).rank - stateOf(b).rank)[0] || f.pick;
}

const shown = computed(() => {
  const list = catalogFamilies(fitting.value.map(v => v.m)).map(f => {
    const m = pick(f);
    const state = stateOf(m);
    const tools = state.model && (state.loaded || runtimeName(state.model)) ? modelTools(state.model) : [];
    const runtime = m.kind === 'computer-use' ? 'skycua' : m.model === 'FermionResearch/Neutrino-2' ? 'fermion' : m.model === 'tencent/Joi-C1-Avatar' ? 'joi' : '';
    return { ...f, m, state, fit: catalogFit(m, budget.value), variant: recommendedVariant(m), tools, runtime };
  });
  const size = f => f.m.download_gb;
  const speed = f => f.variant.decode_tok_s ?? -1;
  switch (sort.value) {
    case 'name':
      return list.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base', numeric: true }));
    case 'size':
      return list.sort((a, b) => size(a) - size(b));
    case 'speed':
      return list.sort((a, b) => speed(b) - speed(a) || size(a) - size(b));
    case 'memory':
      return list.sort((a, b) => (a.variant.memory_gb ?? Infinity) - (b.variant.memory_gb ?? Infinity) || size(a) - size(b));
    default:
      return list.sort((a, b) => a.fit.rank - b.fit.rank || size(a) - size(b));
  }
});
function launch(f, tool) {
  const m = f.state.model;
  emit('use', m.kind, m.id, tool.kind);
}

function toggle(f) {
  open[f.id] = !open[f.id];
}

// The abilities a row lists: not the one its kind is named for.
const KIND_CAP = { embedding: 'embeddings', image: 'text-to-image', 'speech-to-text': 'speech-to-text', 'text-to-speech': 'text-to-speech', video: 'text-to-video', depth: 'depth-estimation', segmentation: 'segmentation', ocr: 'ocr', music: 'text-to-music' };
function rowCaps(f) {
  const m = f.m;
  const kind = catalogGroup(m);
  return m.capabilities.filter((c) => CAP_LABEL[c] && c !== kind && c !== KIND_CAP[m.kind]);
}

function speedText(m) {
  if (m.capabilities.includes('rerank')) return '—';
  const v = recommendedVariant(m);
  if (v.decode_tok_s) return `~${v.decode_tok_s >= 10 ? v.decode_tok_s.toFixed(0) : v.decode_tok_s.toFixed(1)} tok/s`;
  if (m.kind === 'chat' && v.runs_on === 'cpu' && !props.catalog?.calibrated) return '…';
  return '—';
}

function variantLine(m) {
  const v = recommendedVariant(m);
  const size = m.cached && m.checkpoint_bytes != null
    ? `${fmtWeights(m.checkpoint_bytes)} on disk`
    : `${fmtGb(m.download_gb)} download`;
  if (m.kind === 'computer-use') return `${size} · Local SkyCUA service`;
  if (m.model === 'inclusionAI/GroovaMusic') return `${size} · Local CUDA runtime`;
  if (v.runs_on === 'catalog-only') return `${size} · Catalog only`;
  const parts = [size, `${fmtGb(v.memory_gb)} in memory`];
  if (v.label && v.label !== m.packaging && v.label !== 'as stored') parts.push(`runs as ${v.label.replace('--quant ', '')}`);
  const s = speedText(m);
  if (s !== '—' && s !== '…') parts.push(s);
  return parts.join(' · ');
}

// The note's first clause, for the row.
function summary(note) {
  if (!note) return '';
  const cut = note.search(/[;:(]|\. /);
  return (cut > 0 ? note.slice(0, cut) : note).trim();
}

function accelText(m) {
  const v = recommendedVariant(m);
  return v.runs_on === 'catalog-only' ? '' : (v.accelerator || '').replace(/, streamed from disk$/, '');
}

const visiblePresets = computed(() => (props.catalog?.presets || []).filter((p) =>
  group.value === 'all' || (p.pipeline === 'longcat-avatar' ? 'video' : 'image') === group.value,
));

function presetsOf(f) {
  return (props.catalog?.presets || []).filter((p) => f.members.some((m) => m.model === p.base));
}

const musicCmd = 'oxinfer music --model inclusionAI/GroovaMusic --input request.json -o song.wav';
const copyStatus = ref('');
async function copyMusic() {
  try {
    await writeClipboard(musicCmd);
    copyStatus.value = 'Command copied';
  } catch {
    copyStatus.value = 'Select and copy the command above.';
  }
}

function setup(m) {
  emit('setup', m.model, m);
}

function setupLabel(m) {
  const s = stateOf(m);
  return s.rank <= 3 ? 'Load…' : 'Set up…';
}

function clearFilters() {
  query.value = '';
  caps.value = [];
  group.value = 'all';
  fitsOnly.value = false;
  availability.value = device.value = 'all';
}
</script>

<template>
  <section class="catalog-section" aria-labelledby="cat-h">
    <h2 id="cat-h" class="sr-only">Catalog</h2>
    <div class="filters">
      <label class="mobile-kind">Kind
        <select v-model="group" aria-label="Kind of model">
          <option v-for="[g, label] in GROUPS.filter(([g]) => counts[g] || g === 'all' || g === group)" :key="g" :value="g">{{ label }} ({{ counts[g] || 0 }})</option>
        </select>
      </label>
      <div class="modes tabs" role="group" aria-label="Kind of model">
        <button v-for="[g, label] in GROUPS.filter(([g]) => counts[g] || g === 'all' || g === group)" :key="g" type="button" :aria-pressed="group === g" @click="group = g">
          {{ label }} <span class="count">{{ counts[g] || 0 }}</span>
        </button>
      </div>
      <div class="filter-row">
        <input v-model="query" class="field search" type="search" placeholder="Search models, publishers or abilities" aria-label="Search the catalog" />
        <button type="button" class="quiet" :aria-expanded="extra" aria-controls="model-filters" @click="extra = !extra">Filters{{ caps.length || device !== 'all' || availability !== 'all' ? ' · ' + (caps.length + Number(device !== 'all') + Number(availability !== 'all')) : '' }}</button>
        <label v-if="fitKnown" class="toggle">
          <input v-model="fitsOnly" type="checkbox" />
          Fits this computer
        </label>
        <label v-if="group === 'chat'" class="toggle">
          <input v-model="textOnly" type="checkbox" @change="toggleTextOnly" />
          Text input only
        </label>
        <label class="inline sort">Sort
          <select v-model="sort" aria-label="Sort by">
            <option v-for="[k, label] in SORTS" :key="k" :value="k">{{ label }}</option>
          </select>
        </label>
      </div>
      <div id="model-filters" v-show="extra" class="advanced">
        <div class="filter-row">
          <label class="inline">Availability
            <select v-model="availability">
              <option value="all">Any</option>
              <option value="loaded">In use</option>
              <option value="downloaded">Downloaded here</option>
              <option v-if="store.cluster || availability === 'remote'" value="remote">On other members</option>
              <option value="ready">In use or downloaded anywhere</option>
              <option value="servable">Supported by server</option>
            </select>
          </label>
          <label class="inline">Default execution
            <select v-model="device">
              <option value="all">Any</option>
              <option value="gpu">GPU</option>
              <option value="mixed">GPU prompt, CPU decode</option>
              <option value="cpu">CPU</option>
              <option value="external">CLI, local service or catalog only</option>
            </select>
          </label>
        </div>
        <div v-if="capChoices.length" class="chips" role="group" aria-label="Abilities (all of those picked)">
          <button v-for="c in capChoices" :key="c" type="button" class="chip" :aria-pressed="caps.includes(c)" @click="toggleCap(c)">{{ CAP_LABEL[c] }}</button>
        </div>
      </div>
      <p class="hint result-count" role="status" aria-live="polite">
        <template v-if="catalog">
          {{ shown.length }} model{{ shown.length === 1 ? '' : 's' }} · {{ fitting.length }} version{{ fitting.length === 1 ? '' : 's' }}
          <button v-if="shown.length" type="button" class="link" aria-haspopup="dialog" @click="compare()">Compare models</button>
          <template v-if="hidden"> · {{ hidden }} hidden by fit <button type="button" class="link" @click="fitsOnly = false">Show them</button></template>
          <button v-if="filtered" type="button" class="link" @click="clearFilters">Clear filters</button>
        </template>
      </p>
    </div>
    <CatalogCompare v-if="comparing && catalog" v-bind="comparing" :models="catalog.models" :budget="budget"
      :labels="CAP_LABEL" :state-of="stateOf" @close="comparing = null"
      @setup="(spec, m, precision) => emit('setup', spec, m, precision)" />
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-else-if="!catalog" class="hint" role="status">Checking this computer…</p>
    <p v-else-if="!shown.length" class="hint">No single version matches all the selected filters.</p>
    <table v-if="shown.length" class="catalog">
      <caption class="sr-only">Catalog models</caption>
      <colgroup>
        <col class="c-name" />
        <col class="c-kind" />
        <col class="c-params" />
        <col class="c-size" />
        <col class="c-fit" />
        <col class="c-speed" />
        <col class="c-act" />
      </colgroup>
      <thead>
        <tr>
          <th scope="col">Model</th>
          <th scope="col">Kind</th>
          <th scope="col" class="num-col">Parameters</th>
          <th scope="col" class="num-col">Size</th>
          <th scope="col">Fit</th>
          <th scope="col" class="num-col">Speed</th>
          <th scope="col"><span class="sr-only">Actions</span></th>
        </tr>
      </thead>
      <tbody v-for="f in shown" :key="f.id" :class="{ open: open[f.id] }" :data-family="f.id">
        <tr class="fam">
          <th scope="row" class="name-cell">
            <button type="button" class="expander" :aria-expanded="!!open[f.id]" :aria-controls="`fam-${f.id}`" @click="toggle(f)">
              <span class="chev" aria-hidden="true"></span>
              <span class="fam-name">{{ f.name }}</span>
            </button>
            <span v-if="f.state.text" :class="['badge', 'state', f.state.cls]">{{ f.state.text }}</span>
            <span class="sub">
              <template v-if="f.members.length > 1">{{ f.members.length }} versions · </template>{{ f.m.packaging }}<template v-if="f.m.derivative"> · {{ f.m.derivative }}</template>
              <template v-if="summary(f.m.note)"> · <span :title="f.m.note">{{ summary(f.m.note) }}</span></template>
            </span>
          </th>
          <td class="kind-cell" data-label="Kind">
            <span class="kind">{{ KIND_LABEL[catalogGroup(f.m)] || KIND_LABEL[f.m.kind] || f.m.kind }}</span>
            <span v-for="c in rowCaps(f)" :key="c" class="cap">{{ CAP_LABEL[c] }}</span>
          </td>
          <td class="num-col" data-label="Parameters">
            {{ fmtParams(f.m.params_b) }}<small v-if="f.m.active_params_b" class="active">{{ fmtParams(f.m.active_params_b) }} active</small>
          </td>
          <td class="num-col" data-label="Size">{{ fmtGb(f.m.download_gb) }}</td>
          <td data-label="Fit"><span :class="['badge', 'fit-badge', f.fit.cls]">{{ f.fit.text }}</span></td>
          <td class="num-col" data-label="Speed">{{ speedText(f.m) }}</td>
          <td class="act-cell">
            <button v-if="f.tools.length" type="button" class="quiet small" :aria-label="`Open ${f.state.model.id} in ${f.tools[0].label}`" @click="launch(f, f.tools[0])">Open</button>
            <button v-else-if="f.runtime" type="button" class="quiet small" :aria-expanded="!!open[f.id]" :aria-controls="`fam-${f.id}`" @click="toggle(f)">{{ { skycua: 'Service setup', fermion: 'Fermion setup', joi: 'Joi setup' }[f.runtime] }}</button>
            <button v-else-if="f.m.model === 'inclusionAI/GroovaMusic'" type="button" class="quiet small" :aria-expanded="!!open[f.id]" :aria-controls="`fam-${f.id}`" @click="toggle(f)">Local CLI</button>
            <button v-else-if="f.m.servable === false" type="button" class="quiet small" :aria-expanded="!!open[f.id]" :aria-controls="`fam-${f.id}`" @click="toggle(f)">Details</button>
            <button v-else type="button" class="quiet small" :aria-label="`${setupLabel(f.m).replace('…', '')} ${f.m.model}`" @click="setup(f.m)">{{ setupLabel(f.m) }}</button>
          </td>
        </tr>
        <tr v-if="open[f.id]" :id="`fam-${f.id}`" class="detail">
          <td colspan="7">
            <div class="detail-grid">
              <div v-if="f.members.length > 1" class="versions">
                <fieldset v-if="f.packagings.length" class="choices">
                  <legend>Versions</legend>
                  <label v-for="m in f.packagings" :key="m.model" class="choice">
                    <input type="radio" :name="`v-${f.id}`" :value="m.model" :checked="f.m.model === m.model" @change="chosen[f.id] = m.model" />
                    <span>
                      <strong>{{ m.packaging }}</strong> <span class="by">by {{ m.publisher }}</span>
                      <span v-if="m.family_pick" class="badge good">best here</span>
                      <span :class="['badge', catalogFit(m, budget).cls]">{{ catalogFit(m, budget).text }}</span>
                      <span v-if="stateOf(m).text" :class="['badge', stateOf(m).cls]">{{ stateOf(m).text }}</span>
                      <small>{{ variantLine(m) }}</small>
                      <small class="mono">{{ m.model }}</small>
                    </span>
                  </label>
                </fieldset>
                <fieldset v-if="f.derivatives.length" class="choices derivs">
                  <legend>Derivatives <span class="legend-note">(edited weights: uncensored, abliterated, looped)</span></legend>
                  <label v-for="m in f.derivatives" :key="m.model" class="choice">
                    <input type="radio" :name="`v-${f.id}`" :value="m.model" :checked="f.m.model === m.model" @change="chosen[f.id] = m.model" />
                    <span>
                      <strong>{{ m.derivative }}, {{ m.packaging }}</strong> <span class="by">by {{ m.publisher }}</span>
                      <span v-if="m.family_pick" class="badge good">best here</span>
                      <span :class="['badge', catalogFit(m, budget).cls]">{{ catalogFit(m, budget).text }}</span>
                      <span v-if="stateOf(m).text" :class="['badge', stateOf(m).cls]">{{ stateOf(m).text }}</span>
                      <small>{{ variantLine(m) }}</small>
                      <small class="mono">{{ m.model }}</small>
                    </span>
                  </label>
                </fieldset>
              </div>
              <div class="about">
                <p class="mono spec">{{ f.m.model }}</p>
                <button type="button" class="link" aria-haspopup="dialog" @click="compare(f)">Compare this version</button>
                <p class="facts">{{ variantLine(f.m) }}</p>
                <p v-if="accelText(f.m)" class="accel-line"><strong>Runs on:</strong> {{ accelText(f.m) }}</p>
                <p v-if="f.m.disk_short_gb && !f.m.cached" class="error">{{ f.m.disk_short_gb.toFixed(1) }} GB short on disk.</p>
                <div v-if="f.tools.length" class="chips">
                  <button v-for="tool in f.tools" :key="tool.kind" type="button" class="link" @click="launch(f, tool)">Open {{ tool.label }}</button>
                </div>
                <p v-if="f.m.note" class="note">{{ f.m.note }}</p>
                <p v-if="presetsOf(f).length" class="hint">
                  Presets of this model:
                  <template v-for="(p, i) in presetsOf(f)" :key="p.id"><template v-if="i">, </template><button type="button" class="link" @click="emit('setup', p.id, null)">{{ p.id }}</button></template>
                </p>
                <RuntimeSetup v-if="f.runtime" :key="f.runtime" :runtime="f.runtime" />
                <div v-else-if="f.m.model === 'inclusionAI/GroovaMusic'" class="stack" data-testid="music-cli">
                  <p>Review the <a href="https://huggingface.co/inclusionAI/GroovaMusic/blob/main/LICENSE.txt" target="_blank" rel="noreferrer">research license</a>.
                    Install the <a href="https://github.com/inclusionAI/GroovaMusic" target="_blank" rel="noreferrer">CUDA runtime</a> on your own machine and set <code>OXINFER_GROOVA_RUNTIME</code> to its folder.</p>
                  <p>Save <code>style_prompt</code> and <code>lyrics</code> as strings in <code>request.json</code>. The first run downloads the checkpoint locally.</p>
                  <code class="mono spec">{{ musicCmd }}</code>
                  <div class="row-actions wrap">
                    <button type="button" class="quiet" @click="copyMusic">Copy command</button>
                    <span role="status">{{ copyStatus }}</span>
                  </div>
                </div>
                <div v-else-if="f.m.servable === false" class="stack">
                  <p>Catalog only. This version cannot be loaded by the HTTP server.</p>
                  <button v-if="f.m.family === 'magi-2' && catalog.models.some(m => m.model === 'sand-ai/MAGI-2-preview' && m.servable)"
                    type="button" class="quiet" @click="clearFilters(); query = 'sand-ai/MAGI-2-preview'">Find MAGI-2 preview</button>
                </div>
                <button v-else type="button" class="primary" @click="setup(f.m)">{{ setupLabel(f.m) === 'Load…' ? 'Load' : 'Set up' }}{{ f.members.length > 1 ? ` ${f.m.packaging}` : '' }}…</button>
              </div>
            </div>
          </td>
        </tr>
      </tbody>
    </table>

    <template v-if="visiblePresets.length && !query && !caps.length && !fitsOnly && availability === 'all' && device === 'all'">
      <h3 class="presets-h">Presets</h3>
      <p class="hint">A catalog model with LoRAs and generation settings, set up under the preset's name (its LoRAs download with the first load).</p>
      <ul class="plain presets">
        <li v-for="p in visiblePresets" :key="p.id" class="preset" :data-preset="p.id">
          <div class="preset-head">
            <strong class="mono">{{ p.id }}</strong>
            <span v-if="p.listed" class="badge good">Set up</span>
            <span v-else-if="p.base_cached" class="badge">base downloaded</span>
            <button type="button" class="quiet small" @click="emit('setup', p.id, null)">{{ p.base_cached ? 'Load…' : 'Set up…' }}</button>
          </div>
          <p class="hint">{{ p.base }}{{ p.extra_download_gb ? ` + ${p.extra_download_gb} GB of LoRA` : '' }} · {{ Object.entries(p.defaults).map(([k, v]) => `${k} ${v}`).join(', ') }}. {{ p.note }}</p>
        </li>
      </ul>
    </template>
  </section>
</template>

<style scoped>
.filters {
  display: grid;
  gap: 0.6rem;
  margin: 0.75rem 0 0.75rem;
}
.tabs {
  justify-self: start;
  text-wrap: balance;
}
.tabs button {
  font-size: 0.9rem;
  padding: .4rem clamp(.48rem, 1vw, .75rem);
}
.count {
  color: var(--muted);
  font-weight: 500;
  font-size: 0.8rem;
}
.tabs button[aria-pressed='true'] .count {
  color: inherit;
  opacity: 0.8;
}
.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
}
.chip {
  padding: .25rem .65rem;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: transparent;
  font-size: 0.85rem;
}
.chip[aria-pressed='true'] {
  border-color: var(--verdigris-deep);
  background: var(--verdigris-deep);
  color: var(--paper);
}
.filter-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem 1.25rem;
  align-items: center;
}
.filter-row .quiet { margin: 0; }
.search {
  flex: 1 1 14rem;
  min-width: min(100%, 12rem);
}
.advanced { display: grid; gap: .7rem; padding: .75rem; background: var(--surface); border-radius: .55rem; border: 1px solid var(--line); }
.advanced label, .advanced select, .filters { min-width: 0; max-width: 100%; margin: 0; }
.advanced label { flex-wrap: wrap; }
.result-count .link { margin-left: .55rem; }
.toggle {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  cursor: pointer;
}
.toggle input {
  accent-color: var(--verdigris);
  width: 1.05rem;
  height: 1.05rem;
}
.sort {
  margin: 0;
}
.result-count {
  margin: 0;
}
.catalog {
  width: 100%;
  table-layout: fixed;
  border-collapse: collapse;
  font-size: 0.88rem;
}
.c-kind {
  width: 23%;
}
.c-params {
  width: 6em;
}
.c-size {
  width: 4.5em;
}
.c-fit {
  width: 7.5em;
}
.c-speed {
  width: 6em;
}
.c-act {
  width: 5.5em;
}
.active {
  display: block;
  color: var(--muted);
  font-size: 0.78rem;
}
.state {
  margin-left: 0.35rem !important;
  vertical-align: 0.05em;
}
.catalog thead th {
  text-align: left;
  font-family: var(--display);
  font-weight: 600;
  color: var(--muted);
  border-bottom: 1px solid var(--line);
  padding: 0.35rem 0.6rem 0.35rem 0;
  white-space: nowrap;
}
.catalog td,
.catalog th[scope='row'] {
  padding: 0.45rem 0.6rem 0.45rem 0;
  vertical-align: top;
  text-align: left;
  font-weight: normal;
}
.catalog tbody {
  border-bottom: 1px solid var(--line);
}
.catalog tbody.open {
  background: var(--surface);
}
.name-cell {
  overflow: hidden;
}
.expander {
  display: inline-flex;
  align-items: baseline;
  gap: 0.4rem;
  padding: 0;
  border: 0;
  background: none;
  text-align: left;
  font-family: var(--display);
  font-weight: 650;
  font-size: 0.95rem;
  overflow-wrap: anywhere;
}
.expander:hover .fam-name {
  text-decoration: underline;
  text-underline-offset: 0.15em;
}
.chev {
  flex: none;
  width: 0.5rem;
  height: 0.5rem;
  border-right: 2px solid var(--muted);
  border-bottom: 2px solid var(--muted);
  transform: rotate(-45deg);
  transition: transform 0.12s;
  margin-right: 0.15rem;
}
.expander[aria-expanded='true'] .chev {
  transform: rotate(45deg) translate(-0.1rem, -0.1rem);
}
.sub {
  display: block;
  margin-left: 1.05rem;
  color: var(--muted);
  font-size: 0.8rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.kind {
  display: block;
  font-weight: 600;
}
.cap {
  display: inline-block;
  margin: 0.1rem 0.25rem 0 0;
  padding: 0 0.4rem;
  border-radius: 3px;
  background: var(--line);
  font-size: 0.72rem;
  line-height: 1.5;
  white-space: nowrap;
}
.catalog tr.fam .badge {
  margin-left: 0;
}
.num-col {
  text-align: right !important;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.catalog thead .num-col {
  text-align: right;
}
.act-cell {
  text-align: right !important;
  padding-right: 0 !important;
}
.act-cell .quiet {
  margin-top: 0;
  white-space: nowrap;
}
.detail td {
  padding: 0 0 1rem 1.05rem;
}
.detail-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 1rem 2rem;
}
.detail-grid > :only-child {
  grid-column: 1 / -1;
  max-width: 60rem;
}
.versions {
  display: grid;
  gap: 0.9rem;
  align-content: start;
}
legend {
  font-family: var(--display);
  font-weight: 650;
  margin-bottom: 0.35rem;
  padding: 0;
}
.legend-note {
  font-family: var(--text);
  font-weight: normal;
  color: var(--muted);
  font-size: 0.82rem;
}
.choice .badge {
  margin-left: 0.25rem;
}
.by {
  color: var(--muted);
}
.choice small.mono {
  font-size: 0.75rem;
}
.about p {
  margin: 0 0 0.45rem;
}
.spec {
  font-weight: 600;
}
.facts,
.accel-line {
  font-size: 0.86rem;
}
.accel-line {
  color: var(--muted);
}
.note {
  font-size: 0.86rem;
  line-height: 1.45;
  overflow-wrap: anywhere;
}
.about .primary {
  margin-top: 0.4rem;
}
.presets-h {
  margin: 1.5rem 0 0.25rem;
}
.presets {
  margin-top: 0.5rem;
}
.preset {
  padding: 0.5rem 0;
  border-bottom: 1px solid var(--line);
}
.preset-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}
.preset-head .quiet {
  margin: 0 0 0 auto;
}
.preset .hint {
  margin-top: 0.15rem;
}

/* Narrow: each model is a small block (its name, then its facts in a wrapped line). */
@media (max-width: 1100px) {
  .catalog thead {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
  }
  .catalog colgroup {
    display: none;
  }
  .catalog,
  .catalog tbody,
  .catalog tr,
  .catalog td,
  .catalog th[scope='row'] {
    display: block;
  }
  .catalog tr.fam {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.3rem 0.9rem;
    padding: 0.55rem 0;
  }
  .catalog tr.fam > * {
    padding: 0 !important;
  }
  .name-cell {
    flex: 1 1 100%;
    max-width: none;
    min-width: 0;
  }
  .sub {
    max-width: none;
    white-space: normal;
    display: -webkit-box;
    -webkit-line-clamp: 1;
    -webkit-box-orient: vertical;
  }
  .kind-cell {
    flex: 1 1 100%;
    margin-left: 1.05rem;
  }
  .kind {
    display: inline;
    margin-right: 0.35rem;
  }
  .catalog td.num-col {
    text-align: left !important;
  }
  .catalog td.num-col:first-of-type,
  .catalog td[data-label='Parameters'] {
    margin-left: 1.05rem;
  }
  .act-cell {
    margin-left: auto;
  }
  .detail td {
    padding: 0 0 0.9rem 1.05rem;
  }
  .detail-grid {
    grid-template-columns: 1fr;
  }
}
.mobile-kind { display: none; }
@media (max-width: 760px) {
  .tabs { display: none; }
  .mobile-kind { display: flex; gap: .5rem; align-items: center; }
  .mobile-kind select { flex: 1; }
  .filter-row { gap: .4rem .75rem; }
  .sort { flex-wrap: wrap; }
  .search { flex: 1 1 10rem; min-width: 10rem; width: 0; }
}
</style>
