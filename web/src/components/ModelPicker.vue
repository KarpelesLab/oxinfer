<script setup>
// The model a native view uses, for one kind (chat, image, transcription, speech, embedding): one
// of the server's models, or a downloaded one loaded here. Setting models up (the catalog,
// downloads, the cache) is the Models view (`manage`). In a cluster the list is the cluster's:
// each model says where it is, and a load goes to the member that suits it.
import { computed, inject, ref, watch } from 'vue';
import { store, modelsOf, modelTools, selectModelView, serves, cachedCheckpoints, modelLine, runtimeName, whereLine, loadModel, unloadModel, refresh, fmtBytes, fmtWeights } from '../lib/native.js';

const props = defineProps({
  kind: { type: String, required: true },
  title: { type: String, default: 'Model' },
  modelValue: { type: String, default: '' },
});
const emit = defineEmits(['update:modelValue', 'manage']);

const KIND_WORD = { decision: 'decision', chat: 'chat', image: 'image', depth: 'depth estimation', ocr: 'OCR', transcription: 'speech-to-text', speech: 'text-to-speech', embedding: 'embedding', rerank: 'reranking', voice: 'voice-chat', isolation: 'voice isolation', separation: 'source separation', vad: 'voice activity detection', audio_embedding: 'audio embedding', video: 'video' };
const word = computed(() => KIND_WORD[props.kind] || props.kind);
const models = computed(() => modelsOf(props.kind));
const selectPage = inject('selectPage', null);
const current = computed(() => models.value.find((m) => m.id === props.modelValue));
const shortcuts = computed(() => current.value ? modelTools(current.value).filter(t => t.kind !== props.kind) : []);
function switchTool(kind) {
  const page = selectModelView(current.value, kind);
  if (page) selectPage(page);
}

// A user key picks among the models that are downloaded; it loads one by using it.
const userKey = computed(() => store.status?.role === 'user');
const cached = ref([]);
const pick = ref('');
const quant = ref('');
const canQuantize = computed(() => pick.value && props.kind === 'chat' && !pick.value.includes(':') && !/gguf$/i.test(pick.value));
const error = ref('');
const working = ref(false);

// Downloaded models of this kind that are not listed yet.
const downloaded = computed(() => {
  const listed = new Set((store.status?.models || []).map((m) => m.source));
  const out = cachedCheckpoints(cached.value, props.kind, listed);
  // In a cluster: what is only on other members' disks and that a request cannot name (a file's
  // path there, a member that takes no models on request). Loaded where it is.
  for (const c of store.cluster?.models || []) {
    if (c.listed || c.usable || !serves(c, props.kind) || c.disk.some((d) => d.self) || out.some((d) => d.spec === c.source)) continue;
    out.push({ spec: c.source, bytes: c.size, on: c.disk.map((d) => d.name).join(', ') });
  }
  return out;
});

// What an entry of the list says after its name: "(loaded)", or in a cluster where it is.
function note(m) {
  if (m.cluster) return ` (${whereLine(m.cluster)})`;
  return m.loaded ? ' (loaded)' : '';
}

async function loadCache() {
  if (userKey.value || props.kind === 'computer-use') return;
  try {
    cached.value = (await store.api.cache()).entries;
  } catch {
    cached.value = [];
  }
}

// Keep a valid choice: the current one, else a loaded model, else the first.
watch(
  models,
  (list) => {
    if (list.some((m) => m.id === props.modelValue)) return;
    const m = list.find((x) => x.loaded) || list[0];
    if (m || props.modelValue) emit('update:modelValue', m?.id || '');
  },
  { immediate: true },
);

async function loadSpec() {
  if (!pick.value) return;
  error.value = '';
  working.value = true;
  try {
    const options = canQuantize.value && quant.value ? { quant: quant.value } : {};
    const r = await loadModel(pick.value, { options });
    emit('update:modelValue', r.id);
    pick.value = '';
    await refresh();
    await loadCache();
  } catch (e) {
    error.value = e.message;
  }
  working.value = false;
}

async function loadCurrent() {
  if (!current.value) return;
  error.value = '';
  try {
    await loadModel(current.value.source, { id: current.value.id, options: Object.fromEntries((current.value.options || []).map(o => o.split(/=(.*)/s).slice(0, 2))) });
    await refresh();
  } catch (e) {
    error.value = e.message;
  }
}

async function unload() {
  error.value = '';
  try {
    await unloadModel(props.modelValue);
    await refresh();
  } catch (e) {
    error.value = e.message;
  }
}

const moving = computed(() => ['queued', 'waiting', 'downloading', 'loading'].includes(current.value?.state));
const fraction = computed(() => {
  const l = current.value?.load;
  return l?.total ? l.done / l.total : 0;
});

// Image and video models: the catalog's presets (a base model with LoRAs and settings, `kromoss-dmd2`) not
// listed yet; loading one fetches what it lacks.
const presets = ref([]);
const preset = ref('');
async function loadPresets() {
  if (!['image', 'video'].includes(props.kind) || userKey.value) return;
  try {
    const { data } = await store.api.get('api/web/presets');
    presets.value = data.filter((p) => (p.pipeline === 'longcat-avatar' ? 'video' : 'image') === props.kind);
  } catch {
    presets.value = [];
  }
}
const unlisted = computed(() => presets.value.filter((p) => !(store.status?.models || []).some((m) => m.id === p.id)));
async function loadPreset() {
  if (!preset.value) return;
  error.value = '';
  working.value = true;
  try {
    const r = await loadModel(preset.value);
    emit('update:modelValue', r.id);
    preset.value = '';
    await refresh();
  } catch (e) {
    error.value = e.message;
  }
  working.value = false;
}

// On a direct link the initial status can arrive after mount. Wait for the
// role before requesting either management endpoint.
watch(() => !!store.status && !userKey.value, (allowed) => {
  if (allowed) {
    loadCache();
    loadPresets();
  } else {
    cached.value = [];
    presets.value = [];
  }
}, { immediate: true });
</script>

<template>
  <section :aria-labelledby="`pick-${kind}`">
    <h2 :id="`pick-${kind}`">{{ title }}</h2>
    <template v-if="models.length">
      <label class="block">
        <span class="sr-only">{{ title }}</span>
        <select class="field" :disabled="!!store.running[kind]" :value="modelValue" @change="emit('update:modelValue', $event.target.value)">
          <option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}{{ note(m) }}</option>
        </select>
      </label>
      <p v-if="current" :class="['status', current.state === 'ready' || current.state === 'busy' ? 'ready' : current.state === 'error' ? 'error' : '']" role="status">
        {{ modelLine(current) }}<template v-if="current.loaded && current.memory">, {{ fmtBytes(current.memory) }} of memory</template>.
      </p>
      <div v-if="current && (current.context_length || current.capabilities_source === 'catalog')" class="hint">
        <span v-if="current.context_length">{{ current.context_length.toLocaleString() }} tokens of context.</span>
        <span v-if="current.capabilities_source === 'catalog'">Capabilities estimated from the catalog until loaded.</span>
      </div>
      <div v-if="selectPage && shortcuts.length" class="links">
        <span>Also use for</span>
        <button v-for="t in shortcuts" :key="t.kind" type="button" class="link" :title="t.hint" @click="switchTool(t.kind)">{{ t.label }}</button>
      </div>
      <p v-if="store.cluster && store.placed[current?.id]" class="hint" role="status">{{ store.placed[current.id] }}</p>
      <div v-if="moving && current.load?.total" class="bar" aria-hidden="true"><div class="fill" :style="{ width: `${(fraction * 100).toFixed(1)}%` }"></div></div>
      <div v-if="!userKey && !runtimeName(current)" class="actions">
        <button v-if="current && !current.loaded && !moving" type="button" class="quiet" @click="loadCurrent">Load now</button>
        <button v-if="current && (current.loaded || moving)" type="button" class="quiet" :disabled="current.busy && !moving" @click="unload">{{ moving ? 'Cancel' : 'Unload' }}</button>
      </div>
    </template>
    <p v-else-if="kind === 'computer-use'" class="hint">This server needs a local SkyCUA service. An administrator can enable it with <code>--skycua-port</code>.</p>
    <p v-else-if="userKey" class="hint">No {{ word }} model is downloaded on this server. Setting one up takes an admin key.</p>
    <p v-else class="hint">No {{ word }} model is set up yet. Load one you have downloaded below, or pick one from the catalog.</p>

    <template v-if="downloaded.length">
      <label class="block">Load a downloaded model
        <select v-model="pick" class="field">
          <option value="">Choose…</option>
          <option v-for="d in downloaded" :key="d.spec" :value="d.spec">{{ d.spec }} ({{ fmtWeights(d.bytes) }}{{ d.on ? `, on ${d.on}` : '' }})</option>
        </select>
      </label>
      <div v-if="canQuantize" class="inline">
        Precision
        <select v-model="quant" aria-label="Precision">
          <option value="">As stored</option>
          <option value="q8">8-bit (q8)</option>
          <option value="q4">4-bit (q4)</option>
        </select>
      </div>
      <button type="button" class="primary" :disabled="!pick || working" @click="loadSpec">Load</button>
    </template>
    <template v-if="unlisted.length">
      <label class="block">Load a preset
        <select v-model="preset" class="field" data-testid="preset-picker">
          <option value="">Choose…</option>
          <option v-for="p in unlisted" :key="p.id" :value="p.id">{{ p.id }}: {{ p.note }}{{ p.base_cached ? '' : ` (downloads ${p.base})` }}</option>
        </select>
      </label>
      <button type="button" class="primary" :disabled="!preset || working" @click="loadPreset">Load preset</button>
    </template>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-if="!userKey" class="hint"><button type="button" class="link" @click="emit('manage')">Browse the catalog and set up models</button></p>
  </section>
</template>

<style scoped>
.links { display: flex; align-items: baseline; gap: .25rem .6rem; flex-wrap: wrap; color: var(--muted); font-size: .9rem; margin-top: .55rem; }
.links .link { padding: 0; }
.actions {
  display: flex;
  gap: 0.5rem;
  flex-wrap: wrap;
}
.actions .quiet {
  margin-top: 0.6rem;
}
</style>
