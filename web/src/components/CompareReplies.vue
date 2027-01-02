<script setup>
import ImageTokens, { imageTokenIssue } from './ImageTokens.vue';
import { computed, nextTick, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { HttpChat } from '../lib/chat.js';
import { modelLine, modelsOf, saveBlob, serves, store, whereLine } from '../lib/native.js';
import CopyText from './CopyText.vue';
import DraftInsert from './DraftInsert.vue';
import MediaInput from './MediaInput.vue';
import Reply from './Reply.vue';
import TextActions from './TextActions.vue';

const emit = defineEmits(['busy', 'manage']);
const models = computed(() => modelsOf('chat'));
const ids = ref(['', '']);
const pair = computed(() => ids.value.map(id => models.value.find(m => m.id === id)));
const prompt = ref('');
const system = ref('');
const temperature = ref(0);
const maxTokens = ref(512);
const seed = ref('');
const think = ref(false);
const together = ref(false);
const attachment = shallowRef(null);
const result = ref(null);
const error = ref('');
const busy = ref(false);
const controls = ref(null);
const sides = ['A', 'B'];
const jobs = new Map();
let controller;

// A remote inventory can arrive after the local one. Fill empty slots,
// never silently replace an ID a user has seen if that member drops out.
watch(models, list => {
  const current = list.find(m => m.id === store.chosen.chat);
  if (!ids.value[0] && current) ids.value[0] = current.id;
  for (const i of [0, 1]) {
    if (ids.value[i]) continue;
    const others = list.filter(m => !ids.value.includes(m.id));
    const next = others.find(m => m.loaded || m.cluster?.loaded?.length) || others[0];
    if (next) ids.value[i] = next.id;
  }
}, { immediate: true });

const both = cap => pair.value.every(m => m?.capabilities?.includes(cap) && m.runtime !== 'fermion');
const canThink = computed(() => both('thinking'));
const media = computed(() => {
  const kinds = ['image', 'video', 'audio'].filter(k => both(k + '-input'));
  if (pair.value.every(m => m && serves(m, 'language'))) kinds.push('text');
  return kinds;
});
const kind = computed(() => attachment.value?.type.split('/')[0]);
const imageTokens = ref('');
const canBudget = computed(() => kind.value === 'image' && pair.value.every(m => m?.kind === 'chat' && m.runtime !== 'fermion'));
function tokenLimit(m) {
  if (m?.kind === 'speech') return 16383;
  if (m?.kind === 'image') return m.capabilities?.includes('image-edit') ? 8191 : 4095;
  return (m?.context_length || 32769) - 1;
}
const limit = computed(() => Math.min(...pair.value.map(tokenLimit)));
const problem = computed(() => {
  if (!pair.value.every(Boolean) || ids.value[0] === ids.value[1]) return 'Choose two different available chat models.';
  if (attachment.value && !media.value.includes(kind.value)) return 'Remove the attachment or choose two models that both accept it.';
  if (canBudget.value && imageTokenIssue(imageTokens.value)) return imageTokenIssue(imageTokens.value);
  if (!Number.isInteger(maxTokens.value) || maxTokens.value < 1 || maxTokens.value > limit.value) return 'Leave room for the prompt in both models’ contexts.';
  if (!Number.isFinite(temperature.value) || temperature.value < 0 || temperature.value > 2) return 'Use a temperature from 0 to 2.';
  if (seed.value !== '' && (!Number.isSafeInteger(seed.value) || seed.value < 0)) return 'Use a nonnegative safe integer for the seed.';
  return '';
});
const ready = computed(() => !busy.value && prompt.value.trim() && !problem.value);

function stop(row) {
  if (row.state !== 'waiting' && row.state !== 'running') return;
  row.state = 'stopped';
  jobs.get(row.id)?.stop();
  if (result.value?.rows.every(r => r.state === 'stopped')) controller?.abort();
}
function cancel() {
  controller?.abort();
  result.value?.rows.forEach(stop);
}
onBeforeUnmount(cancel);

async function ask(row, model, input, images) {
  if (row.state !== 'waiting') return;
  const session = new HttpChat(store.api, row.id);
  jobs.set(row.id, session);
  row.state = 'running';
  row.stage = 'Waiting for the first token…';
  // Use the same per-family contracts as Chat. ZONOS3 accepts no
  // reasoning effort. Fermion requires its own thinking switch too.
  const options = { seed: input.seed };
  if (model.kind === 'speech') options.reasoning_effort = undefined;
  if (model.runtime === 'fermion') options.enable_thinking = input.think;
  try {
    row.stats = await session.send(input.prompt, {
      ...input, images, options, topP: 1, tools: false,
    }, {
      onStage: text => { row.stage = text; },
      onText(text, reasoning) {
        row.text = text;
        row.reasoning = reasoning;
        row.stage = reasoning && !text ? 'Thinking…' : 'Writing…';
      },
    });
    row.state = row.stats.stopped ? 'stopped' : 'done';
  } catch (e) {
    if (row.state !== 'stopped') {
      row.state = 'error';
      row.error = e.message;
    }
  } finally {
    jobs.delete(row.id);
    row.stage = '';
  }
}

async function run() {
  if (!ready.value) return;
  const models = pair.value;
  const file = attachment.value;
  const input = {
    prompt: prompt.value.trim(), system: system.value.trim(), temperature: temperature.value, maxTokens: maxTokens.value,
    seed: seed.value === '' ? undefined : seed.value, think: think.value && canThink.value,
    together: together.value, attachment: file?.type,
    imageTokens: canBudget.value && imageTokens.value || undefined,
  };
  // Hold the original request with the answers. Subsequent edits should
  // never relabel a result. Keep file IDs, bytes and links out of exports.
  result.value = { input, rows: models.map(m => ({ id: m.id, state: 'waiting', text: '', reasoning: '' })) };
  const rows = result.value.rows;
  error.value = '';
  controller = new AbortController();
  const { signal } = controller;
  busy.value = true;
  emit('busy', true);
  nextTick(() => controls.value?.scrollIntoView({ block: 'start' }));
  try {
    const images = [];
    if (file) {
      const data = await store.api.files.dataUrl(file, signal);
      signal.throwIfAborted();
      images.push({ kind: file.type.split('/')[0], ...(data.startsWith('file-') ? { fileId: data } : { url: data }) });
    }
    const start = (row, i) => ask(row, models[i], input, images);
    if (input.together) await Promise.all(rows.map(start));
    else for (const [i, row] of rows.entries()) await start(row, i);
  } catch (e) {
    if (!signal.aborted) {
      error.value = e.message;
      result.value = null;
    }
  } finally {
    controller = null;
    busy.value = false;
    emit('busy', false);
  }
}

function save() {
  saveBlob(new Blob([JSON.stringify(result.value, null, 2)], { type: 'application/json' }), 'comparison.json');
}
</script>

<template>
  <main class="pane" aria-label="Compare replies">
    <div class="stack">
      <section>
        <h2>Compare replies</h2>
        <p class="hint">Ask two models the same question. Each starts a fresh conversation without your chat history or tools.</p>
      </section>
      <fieldset :disabled="busy" class="pair">
        <legend class="sr-only">Choose models</legend>
        <div v-for="(side, i) in sides" :key="side">
          <label class="block">Model {{ side }}
            <select class="field" v-model="ids[i]" :aria-label="'Model ' + side">
              <option v-if="!pair[i]" disabled :value="ids[i]">{{ ids[i] ? ids[i] + ' (unavailable)' : 'Choose…' }}</option>
              <option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option>
            </select>
          </label>
          <p v-if="pair[i]" class="hint">{{ pair[i].cluster ? whereLine(pair[i].cluster) : modelLine(pair[i]) }}</p>
        </div>
      </fieldset>
      <p v-if="models.length < 2" class="hint">
        This server needs two chat models.
        <button v-if="store.status?.role !== 'user'" class="link" type="button" @click="emit('manage')">Open Models</button>
      </p>
      <DraftInsert target="compare" :draft="prompt" @insert="prompt = $event" />
      <fieldset :disabled="busy" class="stack">
        <legend class="sr-only">Shared inputs</legend>
        <label class="block">Prompt<textarea class="field" rows="3" v-model="prompt" placeholder="Ask both models…" /></label>
        <div v-if="media.length || attachment">
          <MediaInput v-model="attachment" target="compare" :accept="media.join(',') || 'image,video,audio'" label="Shared attachment" />
          <ImageTokens v-if="canBudget" v-model="imageTokens" />
          <span v-if="media.length" class="hint">Both models accept {{ media.join(', ') }}.</span>
        </div>
        <details class="more">
          <summary>Shared settings</summary>
          <label class="block">System prompt<textarea class="field" rows="2" v-model="system" placeholder="Optional" /></label>
          <div class="row-actions wrap">
            <label class="inline">Longest reply <input type="number" v-model="maxTokens" min="1" :max="limit" class="num" /> tokens</label>
            <label class="inline">Temperature <input type="number" v-model="temperature" min="0" max="2" step="0.1" class="num" /></label>
            <label class="inline">Seed <input type="number" v-model="seed" min="0" class="num" placeholder="random" /></label>
            <label class="inline" v-if="canThink"><input type="checkbox" v-model="think" /> Let both models think first</label>
          </div>
        </details>
        <label class="inline"><input type="checkbox" v-model="together" /> Run both at once</label>
        <p class="hint">{{ together ? 'Concurrent requests can compete for memory and slow each other down.' : 'Runs A, then B. Models may need to download or load first.' }}</p>
      </fieldset>
      <p v-if="!busy && problem && models.length >= 2" class="error" role="alert">{{ problem }}</p>
      <div ref="controls" class="row-actions wrap">
        <button v-if="busy" class="quiet" type="button" @click="cancel">Stop comparison</button>
        <button v-else class="primary" type="button" :disabled="!ready" @click="run">Compare replies</button>
        <template v-if="result && !busy">
          <button type="button" class="link" @click="save">Save comparison JSON</button>
          <button type="button" class="link" @click="result = null">Clear results</button>
        </template>
      </div>
      <p v-if="error" role="alert" class="error">{{ error }}</p>
      <template v-if="result">
        <details class="more">
          <summary>Inputs for these replies</summary>
          <p class="reasoning">{{ result.input.prompt }}</p>
          <p v-if="result.input.system" class="reasoning">System prompt · {{ result.input.system }}</p>
          <p class="hint">
            {{ result.input.together ? 'Concurrent' : 'Sequential' }} · {{ result.input.maxTokens }} tokens maximum · temperature {{ result.input.temperature }}
            <template v-if="result.input.seed != null"> · seed {{ result.input.seed }}</template>
            <template v-if="result.input.think"> · thinking on</template>
            <template v-if="result.input.attachment"> · {{ result.input.attachment }}</template>
          </p>
        </details>
        <p class="hint">Browser timings include loading, queueing and the network. Different models can split the same text into different numbers of tokens.</p>
        <div class="pair">
          <article v-for="(row, i) in result.rows" :key="row.id" :aria-label="'Reply ' + sides[i]">
            <h2>{{ sides[i] }} · {{ row.id }}</h2>
            <div class="row-actions wrap">
              <template v-if="row.state === 'running' || row.state === 'waiting'">
                <span role="status">{{ row.stage || 'Waiting…' }}</span>
                <button type="button" class="link" @click="stop(row)">Stop {{ sides[i] }}</button>
              </template>
              <span v-if="row.state === 'stopped'" role="status">Stopped</span>
              <span v-if="row.stats?.finish === 'length'">Token limit reached</span>
              <template v-if="row.text && row.state !== 'running'">
                <CopyText :text="row.text" :label="'Copy reply ' + sides[i]" />
                <TextActions :text="row.text" />
              </template>
            </div>
            <p v-if="row.error" role="alert" class="error">{{ row.error }}</p>
            <template v-if="row.stats && !row.stats.stopped">
              <div class="metrics">
                <span v-if="row.stats.firstTokenMs != null">{{ (row.stats.firstTokenMs / 1000).toFixed(2) }} s to first token</span>
                <span>{{ (row.stats.elapsedMs / 1000).toFixed(2) }} s total</span>
                <span>{{ row.stats.tokens }} generated tokens</span>
                <span v-if="row.stats.cachedTokens">{{ row.stats.cachedTokens }} / {{ row.stats.promptTokens }} prompt tokens cached</span>
              </div>
              <p v-if="row.stats.hostFallback" class="hint warn-text">CPU fallback · {{ row.stats.hostFallback }}</p>
            </template>
            <details v-if="row.reasoning">
              <summary>Reasoning</summary>
              <p class="reasoning">{{ row.reasoning }}</p>
            </details>
            <Reply v-if="row.text" :text="row.text" :streaming="row.state === 'running'" />
            <p v-else-if="row.state === 'done'" class="hint">No visible answer.</p>
          </article>
        </div>
      </template>
    </div>
  </main>
</template>

<style scoped>
.pane { flex: 1; overflow-wrap: anywhere; }
.stack { margin: auto; max-width: 76rem; }
fieldset, .block { min-width: 0; width: 100%; padding: 0; border: 0; margin: 0; grid-template-columns: minmax(0, 1fr); }
.pair { display: grid; gap: 1rem; grid-template-columns: repeat(2, minmax(0, 1fr)); }
.pair > * { min-width: 0; }
textarea { resize: vertical; }
.row-actions { align-items: center; gap: 0.25rem 1rem; }
.inline, .hint { margin: 0.25rem 0; }
article { background: var(--surface); border: 1px solid var(--line); padding: 1rem; border-radius: 0.6rem; }
article h2 { font-size: 1.05rem; }
article > * + * { margin-top: 0.6rem; }
.metrics { display: flex; flex-wrap: wrap; gap: 0.25rem 1rem; border-block: 1px solid var(--line); padding: 0.5rem 0; color: var(--muted); font-size: 0.88rem; font-variant-numeric: tabular-nums; }
summary { cursor: pointer; }
.reasoning { white-space: pre-wrap; font-size: 0.9rem; }
@media (max-width: 760px) { .pair { grid-template-columns: 1fr; gap: 0.6rem; } }
</style>
