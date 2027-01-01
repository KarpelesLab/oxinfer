<script setup>
// The catalog of the Models view: one row per model (a family of catalog entries: its
// quantizations, formats and derivatives), filtered by kind, ability, fit and text, sorted, and
// expanded to pick a variant, read the note and set it up. The best variant for this machine is
// preselected (one in use or downloaded, else the server's `family_pick`).
import { computed, reactive, ref, watch } from 'vue';
import { store, catalogGroup, catalogGroups, catalogFamilies, catalogFit, catalogVersion, recommendedVariant, fmtParams, fmtGb, fmtWeights } from '../lib/native.js';

const props = defineProps({
  catalog: { type: Object, default: null },
  error: { type: String, default: '' },
  // In a cluster: the other members whose disks have a spec (names).
  membersWith: { type: Function, default: () => [] },
});
const emit = defineEmits(['setup']);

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
  vision: 'Vision',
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
  translation: 'translates',
  'text-to-speech': 'speaks',
  'text-to-audio': 'sound generation',
  'voice-cloning': 'voice cloning',
  'text-to-video': 'text to video',
  'image-to-video': 'image to video',
  'voice-isolation': 'voice isolation',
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
  ['size', 'Size'],
  ['speed', 'Speed'],
];

const group = ref('all');
const query = ref('');
const caps = ref([]); // capability filters, all of which a model has
const sort = ref('recommended');
// "Fits this computer": on by default once the catalog knows this computer's memory.
const fitsOnly = ref(null);
const open = reactive({}); // family id -> expanded
const chosen = reactive({}); // family id -> the entry picked (its `model`)

const budget = computed(() => props.catalog?.hardware?.memory_budget_gb || props.catalog?.hardware?.memory_gb || null);
const fitKnown = computed(() => !!props.catalog?.hardware?.memory_gb);
watch(
  fitKnown,
  (k) => {
    if (fitsOnly.value === null && k) fitsOnly.value = true;
  },
  { immediate: true },
);

const loadedSources = computed(() => new Set((store.status?.models || []).filter((m) => m.loaded || ['queued', 'waiting', 'downloading', 'loading'].includes(m.state)).map((m) => m.source)));
const downloadingSpecs = computed(() => new Set((store.status?.downloads || []).filter((d) => d.operation !== 'verify' && (d.status === 'planning' || d.status === 'downloading')).map((d) => d.model)));

// Where an entry is: in use, downloading, downloaded, on another member, or nowhere yet.
function stateOf(m) {
  if (loadedSources.value.has(m.model)) return { rank: 0, cls: 'good', text: 'In use' };
  if (downloadingSpecs.value.has(m.model)) return { rank: 1, cls: 'warn', text: 'Downloading' };
  if (m.cached) return { rank: 2, cls: 'good', text: 'Downloaded' };
  const on = props.membersWith(m.model);
  if (on.length) return { rank: 3, cls: '', text: `On ${on.join(', ')}` };
  return { rank: 9, cls: '', text: '' };
}

const families = computed(() =>
  catalogFamilies(props.catalog?.models, group.value).map((f) => {
    const caps = new Set(f.members.flatMap((m) => m.capabilities));
    const fits = f.members.map((m) => catalogFit(m, budget.value));
    const hay = [f.name, ...f.members.flatMap((m) => [m.model, m.packaging || '', m.derivative || '', m.note, ...m.capabilities])].join('\n').toLowerCase();
    return {
      ...f,
      caps,
      hay,
      // Fits when one of its variants fits (on the GPU or in memory).
      fits: fits.some((x) => x.rank <= 1),
    };
  }),
);

// Manual choices take precedence over search matches, local copies and the server's proposal.
function current(f) {
  const picked = f.members.find((m) => m.model === chosen[f.id]);
  if (picked) return picked;
  if (f.match) return f.match;
  const here = f.members.filter((m) => m.servable !== false && stateOf(m).rank <= 2).sort((a, b) => stateOf(a).rank - stateOf(b).rank);
  return here[0] || f.pick;
}

const counts = computed(() => {
  const c = { all: 0 };
  // A family with both text and vision editions appears under both kinds.
  for (const f of catalogFamilies(props.catalog?.models)) {
    const members = fitsOnly.value ? f.members.filter((m) => catalogFit(m, budget.value).rank <= 1) : f.members;
    if (!members.length) continue;
    c.all++;
    for (const kind of new Set(members.flatMap(catalogGroups))) c[kind] = (c[kind] || 0) + 1;
  }
  return c;
});

// Abilities that make a kind (all its models have them; the kind tabs filter by those).
const KIND_CAPS = ['embeddings', 'rerank', 'text-to-image', 'speech-to-text', 'text-to-speech', 'text-to-video', 'depth-estimation', 'segmentation', 'ocr', 'voice-isolation', 'text-to-music'];
// The abilities to filter by: those of the models of the kind shown that some of them lack.
const capChoices = computed(() => {
  const seen = new Map();
  let n = 0;
  for (const f of families.value) {
    n++;
    for (const c of f.caps) if (CAP_LABEL[c]) seen.set(c, (seen.get(c) || 0) + 1);
  }
  return Object.keys(CAP_LABEL).filter((c) => caps.value.includes(c) || (seen.get(c) < n && !(group.value === 'all' && KIND_CAPS.includes(c))));
});
// (A kind without an ability picked drops it.)
watch(group, () => {
  const keep = caps.value.filter((c) => families.value.some((f) => f.caps.has(c)));
  if (keep.length !== caps.value.length) caps.value = keep;
});

function toggleCap(c) {
  caps.value = caps.value.includes(c) ? caps.value.filter((x) => x !== c) : [...caps.value, c];
}

// Everything but the fit filter, then the fit filter (its hidden count).
const matching = computed(() => {
  const q = query.value.trim().toLowerCase();
  const words = q ? q.split(/\s+/) : [];
  return families.value
    .filter((f) => caps.value.every((c) => f.caps.has(c)) && words.every((w) => f.hay.includes(w)))
    .map((f) => (q ? { ...f, match: catalogVersion(f, q) } : f));
});
const hidden = computed(() => (fitsOnly.value ? matching.value.filter((f) => !f.fits).length : 0));

const shown = computed(() => {
  const list = fitsOnly.value ? matching.value.filter((f) => f.fits) : [...matching.value];
  const size = (f) => current(f).download_gb;
  const speed = (f) => recommendedVariant(current(f)).decode_tok_s ?? -1;
  const fitRank = (f) => catalogFit(current(f), budget.value).rank;
  switch (sort.value) {
    case 'name':
      return list.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base', numeric: true }));
    case 'size':
      return list.sort((a, b) => size(a) - size(b));
    case 'speed':
      return list.sort((a, b) => speed(b) - speed(a) || size(a) - size(b));
    default:
      return list.sort((a, b) => fitRank(a) - fitRank(b) || size(a) - size(b));
  }
});

function toggle(f) {
  open[f.id] = !open[f.id];
}

// The abilities a row lists: not the one its kind is named for.
const KIND_CAP = { embedding: 'embeddings', image: 'text-to-image', 'speech-to-text': 'speech-to-text', 'text-to-speech': 'text-to-speech', video: 'text-to-video', depth: 'depth-estimation', segmentation: 'segmentation', ocr: 'ocr', audio: 'voice-isolation', music: 'text-to-music' };
function rowCaps(f) {
  const m = current(f);
  const kind = catalogGroup(m);
  return m.capabilities.filter((c) => CAP_LABEL[c] && c !== kind && c !== KIND_CAP[m.kind] && !(c === 'image-input' && kind === 'vision'));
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
    await navigator.clipboard.writeText(musicCmd);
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
}
</script>

<template>
  <section class="catalog-section" aria-labelledby="cat-h">
    <h2 id="cat-h">Catalog</h2>
    <p class="hint">Search by model, publisher or format. Open a row to compare versions and check which ones can run on this computer.</p>
    <div class="filters">
      <div class="modes tabs" role="group" aria-label="Kind of model">
        <button v-for="[g, label] in GROUPS.filter(([g]) => counts[g] || g === 'all' || g === group)" :key="g" type="button" :aria-pressed="group === g" @click="group = g">
          {{ label }} <span class="count">{{ counts[g] || 0 }}</span>
        </button>
      </div>
      <div v-if="capChoices.length" class="chips" role="group" aria-label="Abilities (all of those picked)">
        <button v-for="c in capChoices" :key="c" type="button" class="chip" :aria-pressed="caps.includes(c)" @click="toggleCap(c)">{{ CAP_LABEL[c] }}</button>
      </div>
      <div class="filter-row">
        <input v-model="query" class="field search" type="search" placeholder="Name, version or ability" aria-label="Search the catalog" />
        <label class="toggle">
          <input v-model="fitsOnly" type="checkbox" :disabled="!fitKnown" />
          Fits this computer
        </label>
        <label class="inline sort">
          Sort
          <select v-model="sort" aria-label="Sort by">
            <option v-for="[k, label] in SORTS" :key="k" :value="k">{{ label }}</option>
          </select>
        </label>
      </div>
      <p class="hint result-count" role="status" aria-live="polite">
        <template v-if="catalog">
          {{ shown.length }} model{{ shown.length === 1 ? '' : 's' }}<template v-if="hidden">, {{ hidden }} hidden by “Fits this computer” <button type="button" class="link" @click="fitsOnly = false">Show them</button></template>
        </template>
      </p>
    </div>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-else-if="!catalog" class="hint" role="status">Checking this computer…</p>
    <p v-else-if="!shown.length" class="hint">No model matches. <button type="button" class="link" @click="clearFilters">Clear the filters</button></p>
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
            <span v-if="stateOf(current(f)).text" :class="['badge', 'state', stateOf(current(f)).cls]">{{ stateOf(current(f)).text }}</span>
            <span class="sub">
              <template v-if="f.members.length > 1">{{ f.members.length }} versions · </template>{{ current(f).packaging }}<template v-if="current(f).derivative"> · {{ current(f).derivative }}</template>
              <template v-if="summary(current(f).note)"> · <span :title="current(f).note">{{ summary(current(f).note) }}</span></template>
            </span>
          </th>
          <td class="kind-cell" data-label="Kind">
            <span class="kind">{{ KIND_LABEL[catalogGroup(current(f))] || KIND_LABEL[current(f).kind] || current(f).kind }}</span>
            <span v-for="c in rowCaps(f)" :key="c" class="cap">{{ CAP_LABEL[c] }}</span>
          </td>
          <td class="num-col" data-label="Parameters">
            {{ fmtParams(current(f).params_b) }}<small v-if="current(f).active_params_b" class="active">{{ fmtParams(current(f).active_params_b) }} active</small>
          </td>
          <td class="num-col" data-label="Size">{{ fmtGb(current(f).download_gb) }}</td>
          <td data-label="Fit"><span :class="['badge', 'fit-badge', catalogFit(current(f), budget).cls]">{{ catalogFit(current(f), budget).text }}</span></td>
          <td class="num-col" data-label="Speed">{{ speedText(current(f)) }}</td>
          <td class="act-cell">
            <button v-if="current(f).kind === 'computer-use'" type="button" class="quiet small" :aria-expanded="!!open[f.id]" :aria-controls="`fam-${f.id}`" @click="toggle(f)">Service setup</button>
            <button v-else-if="current(f).model === 'inclusionAI/GroovaMusic'" type="button" class="quiet small" :aria-expanded="!!open[f.id]" :aria-controls="`fam-${f.id}`" @click="toggle(f)">Local CLI</button>
            <button v-else type="button" class="quiet small" :disabled="current(f).servable === false" :aria-label="`${setupLabel(current(f)).replace('…', '')} ${current(f).model}`" @click="setup(current(f))">{{ setupLabel(current(f)) }}</button>
          </td>
        </tr>
        <tr v-if="open[f.id]" :id="`fam-${f.id}`" class="detail">
          <td colspan="7">
            <div class="detail-grid">
              <div v-if="f.members.length > 1" class="versions">
                <fieldset class="choices">
                  <legend>Versions</legend>
                  <label v-for="m in f.packagings" :key="m.model" class="choice">
                    <input type="radio" :name="`v-${f.id}`" :value="m.model" :checked="current(f).model === m.model" @change="chosen[f.id] = m.model" />
                    <span>
                      <strong>{{ m.packaging }}</strong> <span class="by">by {{ m.publisher }}</span>
                      <span v-if="m === f.pick" class="badge good">best here</span>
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
                    <input type="radio" :name="`v-${f.id}`" :value="m.model" :checked="current(f).model === m.model" @change="chosen[f.id] = m.model" />
                    <span>
                      <strong>{{ m.derivative }}, {{ m.packaging }}</strong> <span class="by">by {{ m.publisher }}</span>
                      <span v-if="m === f.pick" class="badge good">best here</span>
                      <span :class="['badge', catalogFit(m, budget).cls]">{{ catalogFit(m, budget).text }}</span>
                      <span v-if="stateOf(m).text" :class="['badge', stateOf(m).cls]">{{ stateOf(m).text }}</span>
                      <small>{{ variantLine(m) }}</small>
                      <small class="mono">{{ m.model }}</small>
                    </span>
                  </label>
                </fieldset>
              </div>
              <div class="about">
                <p class="mono spec">{{ current(f).model }}</p>
                <p class="facts">{{ variantLine(current(f)) }}</p>
                <p v-if="accelText(current(f))" class="accel-line"><strong>Runs on:</strong> {{ accelText(current(f)) }}</p>
                <p v-if="current(f).disk_short_gb && !current(f).cached" class="error">{{ current(f).disk_short_gb.toFixed(1) }} GB short on disk.</p>
                <p v-if="current(f).note" class="note">{{ current(f).note }}</p>
                <p v-if="presetsOf(f).length" class="hint">
                  Presets of this model:
                  <template v-for="(p, i) in presetsOf(f)" :key="p.id"><template v-if="i">, </template><button type="button" class="link" @click="emit('setup', p.id, null)">{{ p.id }}</button></template>
                </p>
                <div v-if="current(f).kind === 'computer-use'" class="stack">
                  <p>Install the <a href="https://github.com/Accio-org/SkyCUA#quick-start-with-the-skycua-vllm-engine" target="_blank" rel="noreferrer">SkyCUA runtime</a> on the server. Set <code>MODEL</code> to a folder for the complete checkpoint, including the backbone and policy.</p>
                  <code class="mono spec">hf download Accio-Lab/SkyCUA-27B --local-dir "$MODEL"</code>
                  <code class="mono spec">skycua-serve --model "$MODEL" --backend vllm</code>
                  <p>Once the service is ready, start oxinfer in another terminal. Open Tools → Computer use to review suggested actions on a screenshot.</p>
                  <code class="mono spec">oxinfer web --model sky=Accio-Lab/SkyCUA-27B --skycua-port 8000</code>
                </div>
                <div v-else-if="current(f).model === 'inclusionAI/GroovaMusic'" class="stack" data-testid="music-cli">
                  <p>Review the <a href="https://huggingface.co/inclusionAI/GroovaMusic/blob/main/LICENSE.txt" target="_blank" rel="noreferrer">research license</a>.
                    Install the <a href="https://github.com/inclusionAI/GroovaMusic" target="_blank" rel="noreferrer">CUDA runtime</a> on your own machine and set <code>OXINFER_GROOVA_RUNTIME</code> to its folder.</p>
                  <p>Save <code>style_prompt</code> and <code>lyrics</code> as strings in <code>request.json</code>. The first run downloads the checkpoint locally.</p>
                  <code class="mono spec">{{ musicCmd }}</code>
                  <div class="row-actions wrap">
                    <button type="button" class="quiet" @click="copyMusic">Copy command</button>
                    <span role="status">{{ copyStatus }}</span>
                  </div>
                </div>
                <button v-else type="button" class="primary" :disabled="current(f).servable === false" @click="setup(current(f))">{{ setupLabel(current(f)) === 'Load…' ? 'Load' : 'Set up' }}{{ f.members.length > 1 ? ` ${current(f).packaging}` : '' }}…</button>
              </div>
            </div>
          </td>
        </tr>
      </tbody>
    </table>

    <template v-if="visiblePresets.length && !query && !caps.length">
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
}
.tabs button {
  font-size: 0.9rem;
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
  padding: 0.1rem 0.65rem;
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
.search {
  flex: 1 1 14rem;
  max-width: 22rem;
}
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
</style>
