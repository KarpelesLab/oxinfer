<script setup>
import SettingsPanel from './SettingsPanel.vue';
// Setting models up on the native backend: the tested models of the catalog (what fits this
// machine, what is downloaded), any other model by its spec, downloads with live progress, the
// models in use and the cache on disk. In a cluster: also the models loaded on the other
// members, their downloads, and what is in their caches.
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import { cacheJobRunning as running, cacheJobFraction as dlFraction, verificationLine, serves, modelTools, selectModelView, store, refresh, fmtBytes, fmtWeights, fmtSecs, fmtAgo, allModels, modelLine, runtimeName, whereLine, unloadModel, opencode } from '../lib/native.js';
import SetupDialog from './SetupDialog.vue';
import CatalogList from './CatalogList.vue';
import OpencodeButtons from './OpencodeButtons.vue';

const emit = defineEmits(['use', 'connect']);

const KIND_LABEL = { language: 'text tools', segmentation: 'segmentation', 'computer-use': 'computer use', decision: 'decisions', audio_embedding: 'audio embeddings', voice: 'voice chat', chat: 'chat', embedding: 'embeddings', rerank: 'reranking', image: 'images', isolation: 'voice isolation', separation: 'source separation', vad: 'voice activity detection', depth: 'depth', ocr: 'OCR', transcription: 'speech to text', speech: 'text to speech' };

const catalog = ref(null);
const catalogError = ref('');
const cache = ref(null);
const cacheError = ref('');
// The downloaded models, in use first, then most recently used (then largest).
const cacheShown = computed(() => [...(cache.value?.entries || [])].sort((a, b) => (b.loaded - a.loaded) || ((b.last_used || 0) - (a.last_used || 0)) || (b.bytes - a.bytes)));
// What the pane shows: the catalog (the default: what this page is mostly for), the downloaded
// models (`?models=downloaded`), or in a cluster what the other members have.
const VIEWS = ['catalog', 'downloaded', 'elsewhere'];
const view = ref(VIEWS.includes(new URLSearchParams(location.search).get('models')) ? new URLSearchParams(location.search).get('models') : 'catalog');
watch(view, (v) => {
  const u = new URL(location.href);
  if (v === 'catalog') u.searchParams.delete('models');
  else u.searchParams.set('models', v);
  history.replaceState(null, '', u);
});
const manual = ref('');
const setup = ref(null); // { spec, model (catalog entry) }
const confirmDelete = ref(null); // a cache entry
const deleteError = ref('');
const deleting = ref(false);
const dialog = ref(null);
let calibration = null;
let catalogRequest = 0;
let cacheRequest = 0;

const ACCEL_KIND = { cpu: 'CPU', metal: 'GPU · Metal', cuda: 'GPU · CUDA', vulkan: 'GPU · Vulkan', gpu: 'GPU', 'neural-engine': 'Neural Engine' };

function accelState(a) {
  if (a.used && a.backend === 'neural-engine') return { cls: 'good', text: 'available' };
  if (a.used && (a.prefill || a.decode)) return { cls: 'good', text: a.backend === 'cpu' ? 'always' : a.decode ? 'prefill + decode' : 'prefill' };
  if (a.available) return { cls: 'muted', text: 'not used' };
  return { cls: 'muted', text: 'none' };
}

async function loadCatalog() {
  clearTimeout(calibration);
  const id = ++catalogRequest;
  try {
    const snapshot = await store.api.catalog();
    if (id !== catalogRequest) return;
    catalog.value = snapshot;
    catalogError.value = '';
    // The CPU speed estimates come a few seconds later.
    if (!catalog.value.calibrated) calibration = setTimeout(loadCatalog, 4000);
  } catch (e) {
    if (id === catalogRequest) catalogError.value = e.message;
  }
}

async function loadCache() {
  const id = ++cacheRequest;
  try {
    const snapshot = await store.api.cache();
    if (id !== cacheRequest) return;
    cache.value = snapshot;
    cacheError.value = '';
  } catch (e) {
    if (id === cacheRequest) cacheError.value = e.message;
  }
}

// Pasted specs get the same notes and load options as a selection from
// the catalog. Only an exact match applies, including a quant if present.
function openSetup(spec, model = catalog.value?.models.find((m) => m.model === spec) || null, precision = '') {
  setup.value = { spec, model, precision };
}

function closeSetup() {
  setup.value = null;
  loadCache();
  loadCatalog();
}

function openManual() {
  const s = manual.value.trim();
  if (s) openSetup(s);
}

async function cancel(d) {
  try {
    if (d.member) await store.api.clusterCancelDownload(d.member.id, d.id);
    else await store.api.cancelDownload(d.id);
  } finally {
    refresh();
  }
}

async function unload(id) {
  try {
    await unloadModel(id);
  } catch (e) {
    store.error = e.message;
  }
  refresh();
}

function askDelete(e) {
  deleteError.value = '';
  confirmDelete.value = e;
  requestAnimationFrame(() => dialog.value?.showModal());
}

function closeDelete() {
  dialog.value?.close();
  confirmDelete.value = null;
}

async function doDelete() {
  const e = confirmDelete.value;
  if (!e) return;
  deleting.value = true;
  deleteError.value = '';
  try {
    await store.api.removeCached(e.name);
    closeDelete();
    await Promise.all([loadCache(), refresh()]);
    loadCatalog();
  } catch (err) {
    deleteError.value = err.message;
  }
  deleting.value = false;
}

// This server's downloads and, in a cluster, the other members' (`member`), running ones first.
const downloads = computed(() => {
  const local = [...(store.status?.downloads || [])].reverse();
  const remote = (store.cluster?.downloads || []).filter((d) => !d.member.self);
  return remote.length ? [...remote, ...local].sort((a, b) => running(b) - running(a)) : local;
});
const activeDownloads = computed(() => downloads.value.filter(running));
// The models in use: this server's and, in a cluster, those the other members list.
const inUse = computed(() => allModels().filter((m) => !m.remote || m.cluster.listed));
// In a cluster: the models in other members' caches that are not on this disk.
const elsewhere = computed(() => (store.cluster?.models || []).filter((c) => c.disk.length && !c.disk.some((d) => d.self)));
// Multiple aliases and replicas can point at the same checkpoint.
const disks = computed(() => {
  const index = new Map();
  for (const c of store.cluster?.models || []) {
    for (const member of c.disk) {
      if (member.self) continue;
      const spec = c.source || c.id;
      if (!index.has(spec)) index.set(spec, new Set());
      index.get(spec).add(member.name);
    }
  }
  return index;
});
function membersWith(spec) {
  return [...(disks.value.get(spec) || [])];
}
const disk = computed(() => store.status?.cache);
const usedFraction = computed(() => (disk.value?.total ? 1 - disk.value.free / disk.value.total : 0));
const cacheTotal = computed(() => (cache.value?.entries || []).reduce((a, e) => a + e.bytes, 0));
const readOnly = computed(() => store.status && !store.status.admin);

function jobStyle(d) {
  if (d.status === 'error' || d.verification?.wrong) return 'error';
  if (d.verification?.missing || d.verification?.no_hash) return 'warn-text';
  return d.status === 'done' ? 'ready' : '';
}

function dlLine(d) {
  if (d.operation === 'verify') return verificationLine(d);
  if (d.status === 'planning') return 'Listing the files…';
  if (d.status === 'done') return `Done: ${fmtBytes(d.done)}${d.elapsed ? ` in ${fmtSecs(d.elapsed)}` : ''}.`;
  if (d.status === 'cancelled') return `Cancelled at ${fmtBytes(d.done)}${d.total ? ` of ${fmtBytes(d.total)}` : ''}. Downloading again resumes it.`;
  if (d.status === 'error') return `Failed: ${d.error}`;
  const parts = [`${fmtBytes(d.done)}${d.total ? ` of ${fmtBytes(d.total)}` : ''}`];
  if (d.speed) parts.push(`${fmtBytes(d.speed)}/s`);
  if (d.eta) parts.push(`${fmtSecs(d.eta)} left`);
  return parts.join(' · ');
}

function useKind(kind, id, tool) {
  const tab = selectModelView(allModels().find((m) => m.id === id) || { kind, id }, tool);
  if (tab) emit('use', tab);
}

// Keep the choice across status refreshes. If a checkpoint disappears,
// fall back to the first complete one still on disk.
const cacheChoice = ref(new Map());
function cachedModel(e) {
  const selected = cacheChoice.value.get(e.name);
  return e.specs.includes(selected) ? selected : e.specs[0];
}
function checkpointLabel(e, model) {
  const size = e.checkpoints?.find((c) => c.model === model)?.bytes;
  const label = e.repo && model.startsWith(e.repo + ':') ? model.slice(e.repo.length + 1) : model;
  return size == null ? label : label + ' · ' + fmtWeights(size);
}
function setupFromCache(e) {
  const spec = cachedModel(e);
  if (spec) openSetup(spec);
}

onMounted(() => {
  loadCatalog();
  loadCache();
});
watch(() => activeDownloads.value.map(d => `${d.member?.id || ""}/${d.id}`), (next, prev) => {
  if (prev.some(id => !next.includes(id))) {
    loadCache();
    loadCatalog();
  }
});
onUnmounted(() => {
  ++catalogRequest;
  ++cacheRequest;
  clearTimeout(calibration);
});
</script>

<template>
  <main class="layout manage">
    <SettingsPanel label="Hardware and models" :summary="disk?.total ? fmtBytes(disk.free) + ' free' : ''">
      <section aria-labelledby="machine-h">
        <h2 id="machine-h">This computer</h2>
        <template v-if="store.status">
          <details class="hardware"><summary>System details</summary><p class="device">{{ store.status.platform }}</p></details>
          <dl class="speed">
            <dt>oxinfer</dt>
            <dd>{{ store.status.version }}</dd>
            <dt>Memory</dt>
            <dd>{{ fmtBytes(store.status.memory) }}{{ store.status.memory_available ? `, ${fmtBytes(store.status.memory_available)} free` : '' }}</dd>
            <dt>For models</dt>
            <dd>{{ store.status.memory_budget ? fmtBytes(store.status.memory_budget) : 'no limit' }}</dd>
            <template v-if="!store.status.accelerators">
              <template v-for="g in store.status.gpus" :key="g.name">
                <dt>GPU</dt>
                <dd>{{ g.name }} ({{ g.backend }}{{ g.memory ? `, ${fmtBytes(g.memory)}` : '' }})</dd>
              </template>
            </template>
          </dl>
          <ul v-if="store.status.accelerators" class="plain accels" aria-label="Accelerators">
            <li v-for="a in store.status.accelerators" :key="`${a.backend}-${a.name}`" :class="['accel', { off: !a.used }]">
              <div class="accel-head">
                <span class="accel-kind">{{ ACCEL_KIND[a.backend] || a.backend }}</span>
                <span :class="['badge', accelState(a).cls]">{{ accelState(a).text }}</span>
              </div>
              <span v-if="a.backend !== 'gpu' && a.backend !== 'neural-engine'" class="accel-name">{{ a.name }}<template v-if="a.memory_gb && a.backend !== 'cpu'"> · {{ a.memory_gb.toFixed(0) }} GB{{ a.unified_memory ? ' unified' : '' }}</template></span>
              <details v-if="a.status" class="hardware"><summary>{{ a.used ? 'How it runs' : 'Why it is idle' }}</summary><span class="accel-status">{{ a.status }}</span></details>
            </li>
          </ul>
        </template>
      </section>

      <section aria-labelledby="disk-h">
        <h2 id="disk-h">Disk</h2>
        <template v-if="disk">
          <div v-if="disk.total" class="bar" role="img" :aria-label="`${fmtBytes(disk.free)} free of ${fmtBytes(disk.total)}`">
            <div class="fill used" :style="{ width: `${(usedFraction * 100).toFixed(1)}%` }"></div>
          </div>
          <p class="device">
            <template v-if="disk.total">{{ fmtBytes(disk.free) }} free of {{ fmtBytes(disk.total) }}. </template>
            Models take {{ fmtBytes(cacheTotal) }} in <code class="path">{{ disk.path }}</code>.
          </p>
        </template>
      </section>

      <section aria-labelledby="inuse-h">
        <h2 id="inuse-h">Models in use</h2>
        <p v-if="store.cluster" class="hint" data-testid="cluster-note">Across the {{ store.cluster.members.length }} members of the cluster: a model runs where it is loaded, whichever member is asked.</p>
        <p v-if="!inUse.length" class="hint">None yet. Loaded models also answer on <code>/v1</code> for other programs.</p>
        <ul class="plain">
          <li v-for="m in inUse" :key="m.id" class="inuse">
            <strong class="mono">{{ m.id }}</strong>
            <span :class="['state', m.state]">{{ modelLine(m) }}</span>
            <span class="row-actions">
              <button v-for="t in modelTools(m)" :key="t.kind" type="button" class="link" :title="t.hint" @click="useKind(m.kind, m.id, t.kind)">Use for {{ KIND_LABEL[t.kind] || t.label.toLowerCase() }}</button>
              <button v-if="(m.kind || 'chat') === 'chat'" type="button" class="link" @click="emit('connect', m.id)">Connect apps</button>
              <button v-if="!runtimeName(m) && (m.loaded || ['queued', 'waiting', 'downloading', 'loading'].includes(m.state))" type="button" class="link" :disabled="m.busy && m.loaded" @click="unload(m.id)">Unload</button>
            </span>
            <OpencodeButtons v-if="serves(m, 'chat') && !m.remote" :id="m.id" />
          </li>
        </ul>
        <p v-if="opencode.error" class="error" role="alert">{{ opencode.error }}</p>
        <p v-else-if="opencode.message" class="hint" role="status">{{ opencode.message }}</p>
      </section>
      <p v-if="readOnly" class="hint warn-text">This server listens beyond this computer without an API key, so downloads, deletions and loads are turned off.</p>
    </SettingsPanel>

    <section class="pane" aria-label="Models">
      <section v-if="downloads.length" class="block-section" aria-labelledby="dl-h">
        <h2 id="dl-h">Downloads and file checks</h2>
        <ul class="plain">
          <li v-for="d in downloads.slice(0, 6)" :key="d.member ? `${d.member.id}/${d.id}` : d.id" class="download">
            <div class="dl-head">
              <span><strong class="mono">{{ d.model }}</strong> <span v-if="d.member" class="badge">on {{ d.member.name }}</span></span>
              <button v-if="running(d)" type="button" class="quiet small" @click="cancel(d)">Cancel</button>
            </div>
            <div v-if="running(d)" class="bar"><div class="fill" :style="{ width: `${(dlFraction(d) * 100).toFixed(1)}%` }"></div></div>
            <p :class="['status', jobStyle(d)]">{{ dlLine(d) }}</p>
            <p v-if="running(d) && d.file" class="hint">File {{ d.index }} of {{ d.count }}: {{ d.file }}</p>
          </li>
        </ul>
      </section>

      <div class="modes views" role="group" aria-label="Show">
        <button type="button" :aria-pressed="view === 'catalog'" data-view="catalog" @click="view = 'catalog'">Catalog</button>
        <button type="button" :aria-pressed="view === 'downloaded'" data-view="downloaded" @click="view = 'downloaded'">
          Downloaded <span class="count">{{ cache ? cache.entries.length : '…' }}</span>
        </button>
        <button v-if="store.cluster" type="button" :aria-pressed="view === 'elsewhere'" data-view="elsewhere" @click="view = 'elsewhere'">
          On other members <span class="count">{{ elsewhere.length }}</span>
        </button>
      </div>

      <template v-if="view === 'catalog'">
        <CatalogList :catalog="catalog" :error="catalogError" :members-with="membersWith" @setup="openSetup" @use="useKind" />

        <section class="block-section" aria-labelledby="any-h">
          <h2 id="any-h">Any other model</h2>
          <form class="manual" @submit.prevent="openManual">
            <input v-model="manual" class="field" type="text" placeholder="org/name, org/name:Q4_K_M or /path/to/model" aria-label="Model spec" spellcheck="false" />
            <button type="submit" class="primary" :disabled="!manual.trim()">Set up…</button>
          </form>
          <p class="hint">A Hugging Face repo id (fetched from the ATOnline mirror when it has it, else Hugging Face), <code>org/name:QUANT</code> for one GGUF file of a repo, or a folder or file on this computer.</p>
        </section>
      </template>

      <section v-if="view === 'downloaded'" class="block-section" aria-labelledby="cache-h">
        <h2 id="cache-h">Downloaded models</h2>
        <p v-if="cacheError" class="error" role="alert">{{ cacheError }}</p>
        <p v-else-if="cache && !cache.entries.length" class="empty-note">No models downloaded yet. <button type="button" class="link" @click="view = 'catalog'">Pick one from the catalog</button>.</p>
        <div v-else-if="cache" class="table-wrap">
          <table class="cache">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Kind</th>
                <th scope="col" class="num-col">Folder size</th>
                <th scope="col">Last used</th>
                <th scope="col"><span class="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="e in cacheShown" :key="e.name">
                <td>
                  <span class="mono wrap">{{ e.repo || e.name }}</span>
                  <span v-if="e.catalog.length" class="badge">catalog</span>
                  <span v-if="e.loaded" class="badge good">in use</span>
                  <span v-if="e.downloading" class="badge warn">downloading</span>
                  <template v-if="e.component">
                    <span class="badge">component</span>
                    <div class="wrap">{{ e.component.role }}</div>
                    <div class="hint wrap">{{ e.component.usage }}</div>
                    <button type="button" class="link wrap" @click="openSetup(e.component.parent)">Set up {{ e.component.parent }}</button>
                  </template>
                  <span v-else-if="!e.usable" class="badge bad">incomplete</span>
                  <select v-else-if="e.specs.length > 1" class="checkpoint" data-testid="cached-checkpoints"
                          :aria-label="'Checkpoint in ' + (e.repo || e.name)" :value="cachedModel(e)"
                          @change="cacheChoice.set(e.name, $event.target.value)">
                    <option v-for="spec in e.specs" :key="spec" :value="spec">{{ checkpointLabel(e, spec) }}</option>
                  </select>
                  <div v-else-if="e.ggufs.length && e.specs.length && e.specs[0] !== e.repo" class="hint wrap">{{ checkpointLabel(e, e.specs[0]) }}</div>
                </td>
                <td>{{ e.component ? 'component' : e.kind || '—' }}</td>
                <td class="num-col">{{ fmtBytes(e.bytes) }}</td>
                <td>{{ fmtAgo(e.last_used) }}</td>
                <td class="row-actions">
                  <button v-if="e.usable && e.kind && e.specs.length" type="button" class="link" @click="setupFromCache(e)">Load…</button>
                  <button type="button" class="link danger" :disabled="e.loaded || e.downloading || readOnly" :title="e.loaded ? 'Unload it first' : e.downloading ? 'Cancel the download first' : ''" @click="askDelete(e)">Delete</button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section v-if="store.cluster && view === 'elsewhere'" class="block-section" aria-labelledby="else-h" data-testid="elsewhere">
        <h2 id="else-h">On other members</h2>
        <p class="hint">Models in the caches of the cluster’s other members. They need no download here: a request for one runs on a member that has it, and Load… proposes that member.</p>
        <p v-if="!elsewhere.length" class="hint">Nothing that is not on this computer too.</p>
        <div v-else class="table-wrap">
          <table class="cache">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Kind</th>
                <th scope="col" class="num-col">Size</th>
                <th scope="col">Where</th>
                <th scope="col"><span class="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="c in elsewhere" :key="c.id">
                <td>
                  <span class="mono wrap">{{ c.id }}</span>
                  <span v-if="c.loaded.length || c.split" class="badge good">in use</span>
                </td>
                <td>{{ c.kind || '—' }}</td>
                <td class="num-col">{{ fmtBytes(c.size) }}</td>
                <td>{{ whereLine(c) }}</td>
                <td class="row-actions">
                  <button type="button" class="link" :disabled="readOnly" @click="openSetup(c.source)">Load…</button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </section>

    <SetupDialog
      v-if="setup" :key="setup.spec" :spec="setup.spec" :model="setup.model" :precision="setup.precision"
      @variant="openSetup"
      @close="closeSetup" @use="(k, id) => (closeSetup(), useKind(k, id))"
    />

    <dialog ref="dialog" class="confirm" aria-labelledby="del-h" @close="confirmDelete = null">
      <template v-if="confirmDelete">
        <h2 id="del-h">Delete {{ confirmDelete.repo || confirmDelete.name }}?</h2>
        <p>{{ fmtBytes(confirmDelete.bytes) }} in <code class="path">{{ confirmDelete.path }}</code> will be removed from the disk. Downloading it again takes the whole download.</p>
        <p v-if="deleteError" class="error" role="alert">{{ deleteError }}</p>
        <div class="actions">
          <button type="button" class="primary danger-bg" :disabled="deleting" @click="doDelete">{{ deleting ? 'Deleting…' : 'Delete' }}</button>
          <button type="button" class="quiet" autofocus @click="closeDelete">Keep it</button>
        </div>
      </template>
    </dialog>
  </main>
</template>

<style scoped>
.hardware { margin-top: .35rem; color: var(--muted); font-size: .9rem; overflow-wrap: anywhere; }
.hardware summary { color: var(--verdigris-deep); cursor: pointer; }
.manage {
  grid-template-columns: minmax(16rem, 21rem) 1fr;
}
.pane {
  overflow-y: auto;
  padding: 1.25rem clamp(1rem, 4vw, 3rem) 3rem;
}
.block-section + .block-section {
  margin-top: 2.25rem;
}
.catalog-section + .block-section {
  margin-top: 2.25rem;
}
.views {
  margin-bottom: 1.25rem;
}
.views button {
  font-size: 0.95rem;
}
.count {
  color: var(--muted);
  font-weight: 500;
  font-size: 0.8rem;
}
.views button[aria-pressed='true'] .count {
  color: inherit;
  opacity: 0.8;
}
.block-section + .views {
  margin-top: 1.75rem;
}
.accels {
  margin-top: 0.6rem;
}
.accel {
  display: grid;
  gap: 0.1rem;
  padding: 0.45rem 0;
  border-top: 1px solid var(--line);
  font-size: 0.86rem;
}
.accel.off .accel-kind,
.accel.off .accel-name {
  color: var(--muted);
}
.accel-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.5rem;
}
.accel-kind {
  font-family: var(--display);
  font-weight: 650;
}
.accel-name {
  overflow-wrap: anywhere;
}
.accel-status {
  color: var(--muted);
  font-size: 0.82rem;
}
.badge.muted {
  color: var(--muted);
}
.manual {
  display: flex;
  gap: 0.6rem;
  flex-wrap: wrap;
  max-width: 44rem;
}
.manual .field {
  flex: 1 1 18rem;
}
.manual .primary {
  margin-top: 0;
}
.download {
  padding: 0.6rem 0;
  border-bottom: 1px solid var(--line);
  max-width: 44rem;
}
.dl-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.6rem;
}
.download .bar {
  margin-top: 0.5rem;
}
.inuse {
  grid-template-columns: minmax(0, 1fr);
  display: grid;
  gap: 0.1rem;
  padding: 0.45rem 0;
  border-bottom: 1px solid var(--line);
  font-size: 0.9rem;
}
.state {
  color: var(--muted);
}
.state.ready,
.state.busy {
  color: var(--verdigris-deep);
}
.state.error {
  color: var(--error);
}
.used {
  background: var(--copper);
}
.path {
  overflow-wrap: anywhere;
}
.empty-note {
  margin: 0.5rem 0 0;
  color: var(--muted);
  font-family: var(--display);
  font-size: 1.15rem;
}
.table-wrap {
  overflow-x: auto;
}
.cache {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
}
.checkpoint {
  display: block;
  margin-top: 0.35rem;
  max-width: min(26rem, 72vw);
  font-size: inherit;
}
.cache th {
  text-align: left;
  font-family: var(--display);
  font-weight: 600;
  color: var(--muted);
  border-bottom: 1px solid var(--line);
  padding: 0.35rem 0.6rem 0.35rem 0;
}
.cache td {
  padding: 0.4rem 0.6rem 0.4rem 0;
  border-bottom: 1px solid var(--line);
  vertical-align: top;
}
.wrap {
  overflow-wrap: anywhere;
}
.num-col {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.inuse .row-actions { flex-wrap: wrap; gap: .25rem .8rem; white-space: normal; }
.row-actions {
  display: flex;
  gap: 0.9rem;
  white-space: nowrap;
}
.confirm .actions .primary,
.confirm .actions .quiet {
  margin-top: 0.4rem;
}
.warn-text {
  color: var(--copper);
}
@media (max-width: 760px) {
  .manage {
    grid-template-columns: 1fr;
  }
}
</style>
