<script setup>
import SettingsPanel from './SettingsPanel.vue';
// SkyCUA proposes an ordered plan for the supplied screenshot. Keep all
// output inert and only add a step to history when the user confirms it.
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { store, modelsOf } from '../lib/native.js';
import { mediaUrl, releaseUrl } from '../lib/files.js';
import ModelPicker from './ModelPicker.vue';
import MediaInput from './MediaInput.vue';

const emit = defineEmits(['manage']);
const model = computed({
  get: () => store.chosen['computer-use'] || '',
  set: (id) => (store.chosen['computer-use'] = id),
});
const domain = ref('desktop');
const mode = ref('skycua_dual');
const tokens = ref('');
const task = ref('');
const file = shallowRef(null);
const preview = ref('');
const busy = ref(false);
const error = ref('');
const result = shallowRef(null);
const plan = computed(() => result.value?.plan);
const markers = ref(true);
const history = shallowRef([]);
const feedback = ref('');
const ready = computed(() => !busy.value && file.value && task.value.trim() && modelsOf('computer-use').some((m) => m.id === model.value));
let frames = [];
let episode;
let controller;

function clear() {
  controller?.abort();
  controller = null;
  busy.value = false;
  error.value = '';
  feedback.value = '';
  result.value = null;
}

function reset() {
  clear();
  frames = [];
  history.value = [];
  episode = null;
}

watch([model, task, domain, mode], reset);
watch([file, tokens], clear);
watch(file, (f, _, cleanup) => {
  const url = f && mediaUrl(f);
  preview.value = url || '';
  if (url) cleanup(() => releaseUrl(url));
});
onBeforeUnmount(clear);

// Also available on HTTP over the local network.
function newId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join('');
}

async function propose() {
  if (!ready.value) return;
  clear();
  busy.value = true;
  controller = new AbortController();
  const { signal } = controller;
  try {
    episode ??= newId();
    const body = { model: model.value, task: task.value.trim(), domain: domain.value, mode: mode.value, episode_id: episode, request_id: newId() };
    if (tokens.value !== '') body.max_new_tokens = tokens.value;
    body.image = await store.api.files.dataUrl(file.value, signal);
    if (history.value.length) {
      body.step = history.value.length;
      body.history = history.value;
      body.history_frames = [];
      for (const frame of frames) body.history_frames.push(await store.api.files.dataUrl(frame, signal));
    }
    const data = await store.api.post('v1/cua/act', body, { signal });
    if (data.status !== 'ok') throw new Error(data.error_message || data.failure_kind || 'No proposal received.');
    if (!signal.aborted) result.value = data;
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) {
      busy.value = false;
      controller = null;
    }
  }
}

function record() {
  const accepted_route = result.value.route.accepted;
  const step = { step: history.value.length, accepted_route, plan: plan.value, feedback: feedback.value.trim() };
  if (accepted_route === 'native') step.native_response = plan.value.raw_text;
  history.value = [...history.value, step];
  frames = [...frames, file.value].slice(-9);
  file.value = null;
}

function details(action) {
  return Object.entries(action)
    // The v1 server serializes all optional action fields. Keep zero-valued
    // arguments such as the first tab index, and hide unused defaults.
    .filter(([k, v]) => k !== 'kind' && k !== 'raw_args' && v != null && v !== false
      && !(Array.isArray(v) && !v.length) && !(k === 'repeat' && v === 1))
    .map(([k, v]) => {
      if ((k === 'point' || k === 'end_point') && validPoint(v)) {
        return (k === 'point' ? 'at' : 'to') + ' (' + v.map((n) => +(100 * n).toFixed(2) + '%').join(', ') + ')';
      }
      return k.replaceAll('_', ' ') + ' ' + JSON.stringify(v);
    }).join(' · ');
}

function validPoint(p) {
  return plan.value?.coordinate_protocol === 'normalized_0_1' && Array.isArray(p) && p.length === 2
    && p.every((n) => Number.isFinite(n) && n >= 0 && n <= 1);
}

const points = computed(() => {
  if (!plan.value) return [];
  return plan.value.actions.flatMap((a, i) => [a.point, a.end_point].flatMap((p, end) => {
    if (!validPoint(p)) return [];
    return [{ x: p[0] * 100 + '%', y: p[1] * 100 + '%', label: String(i + 1) + (end ? 'b' : a.end_point ? 'a' : '') }];
  }));
});
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <ModelPicker v-model="model" kind="computer-use" title="Computer use model" @manage="emit('manage')" />
      <section aria-labelledby="cua-settings">
        <h2 id="cua-settings">Settings</h2>
        <label class="block">Domain
          <select v-model="domain" class="field">
            <option value="desktop">Desktop</option>
            <option value="browser">Browser</option>
            <option value="mobile">Mobile</option>
            <option value="grounding">Grounding (locate a target)</option>
          </select>
        </label>
        <label class="block">Inference mode
          <select v-model="mode" class="field">
            <option value="skycua_dual">Dual (fast with reasoning)</option>
            <option value="skycua_fast">Fast policy only</option>
            <option value="native_think">Backbone with thinking</option>
            <option value="native_no_think">Backbone without thinking</option>
          </select>
        </label>
        <label class="inline">Max new tokens <input v-model="tokens" class="num" type="number" form="cua" min="1" max="16384" placeholder="auto" /></label>
      </section>
    </SettingsPanel>
    <section class="pane" aria-label="Computer use">
      <div class="stack">
        <form id="cua" class="stack" @submit.prevent="propose">
          <h2>Propose the next step</h2>
          <p>Share a screenshot and a task to see what the model suggests. This page never controls your device.</p>
          <label class="block">Task
            <textarea v-model="task" rows="2" class="field" placeholder="Open the formatting menu" required></textarea>
          </label>
          <div v-if="history.length">
            <p role="status">Step {{ history.length + 1 }} · Choose the updated screenshot. <button class="link" type="button" @click="reset">Clear history</button></p>
            <p class="hint">Each request includes your confirmed steps and up to nine prior screenshots. Changing the task, model, domain or mode clears this history.</p>
          </div>
          <MediaInput v-model="file" target="computer-use" label="Screenshot" accept="image/png,image/jpeg" />
          <p class="hint">PNG or JPEG up to 16 megapixels. Remove sensitive details before sharing.</p>
          <div class="actions">
            <button class="primary" type="submit" :disabled="!ready">{{ busy ? 'Checking screenshot…' : 'Propose actions' }}</button>
            <button v-if="busy" type="button" class="link" @click="clear">Cancel</button>
          </div>
        </form>
        <p v-if="error" role="alert" class="error">{{ error }}</p>
        <template v-if="plan">
          <p role="status">
            <strong>{{ result.route.accepted === 'fast' ? 'Fast policy' : 'Backbone' }}</strong> · {{ result.route.reason?.replaceAll('_', ' ') }}
            <template v-if="result.route.fallback"> · fallback</template>
            <template v-if="result.timing_ms?.server_total != null"> · {{ Math.round(result.timing_ms.server_total) }} ms</template>
          </p>
          <ol v-if="plan.actions.length" aria-label="Proposed actions">
            <li v-for="(action, i) in plan.actions" :key="i"><strong>{{ action.kind }}</strong> {{ details(action) }}</li>
          </ol>
          <p v-if="plan.terminal"><strong>{{ plan.terminal.replaceAll('_', ' ') }}</strong> {{ plan.terminal_message }}</p>
          <label v-if="points.length" class="inline"><input v-model="markers" type="checkbox" /> Show action markers</label>
        </template>
        <figure v-if="preview">
          <img :src="preview" alt="Selected screenshot" />
          <svg v-if="markers && points.length" width="100%" height="100%" aria-hidden="true">
            <g v-for="p in points" :key="p.label">
              <circle :cx="p.x" :cy="p.y" r="12" />
              <text :x="p.x" :y="p.y" text-anchor="middle" dominant-baseline="central">{{ p.label }}</text>
            </g>
          </svg>
        </figure>
        <details v-if="plan" class="more">
          <summary>Response JSON</summary>
          <pre class="log">{{ JSON.stringify(result, null, 2) }}</pre>
        </details>
        <div v-if="plan?.actions.length && !plan.terminal && domain !== 'grounding'">
          <p>To continue after performing the actions yourself, record them and choose a new screenshot.</p>
          <label class="block">Feedback (optional)<input v-model="feedback" class="field" placeholder="The menu opened" /></label>
          <button type="button" class="quiet" @click="record">Record completed step</button>
        </div>
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack { grid-template-columns: minmax(0, 1fr); max-width: 64rem; overflow-wrap: anywhere; }
p, ol { margin: 0; }
textarea { resize: vertical; }
:deep(.media-input .block) { grid-template-columns: minmax(0, 1fr); }
figure { position: relative; margin: 0; justify-self: start; max-width: 100%; }
img { display: block; max-width: 100%; max-height: 60vh; image-orientation: none; }
svg { position: absolute; inset: 0; pointer-events: none; overflow: visible; }
circle { fill: #9f2e1e; stroke: white; stroke-width: 2px; }
text { font-size: 13px; font-weight: 700; fill: white; }
</style>
