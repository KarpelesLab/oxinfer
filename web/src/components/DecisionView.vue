<script setup>
// Clef-2 reads a record once and answers a set of typed questions together.
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue';
import { modelsOf, store } from '../lib/native.js';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage']);
const model = computed({ get: () => store.chosen.decision || '', set: (id) => (store.chosen.decision = id) });
const selected = computed(() => modelsOf('decision').some((m) => m.id === model.value));
const record = ref('Our checkout started returning errors and orders are blocked.');
const asJson = ref(false);
const files = ref([]);
let nextKey = 0;
function question(type = 'choice', id = '', instructions = '', criteria = '') {
  return { key: ++nextKey, type, id, instructions, criteria };
}
const questions = ref([
  question('choice', 'department', 'Which team should handle the message?', 'billing = Payments or invoices\ntechnical = Bugs or outages'),
  question('score', 'urgency', 'How soon does this need attention?', 'Can wait\nThis week\nToday'),
  question('noul', 'outage', 'Is a service down?'),
]);
const result = ref(null);
const answers = ref(null);
const error = ref('');
const working = ref(false);
let pending;

function reset() {
  pending?.abort();
  pending = null;
  working.value = false;
  result.value = null;
  error.value = '';
}
watch([model, selected, record, asJson, files, questions], reset, { deep: true });
onBeforeUnmount(reset);

function buildRequest() {
  let state = record.value;
  if (asJson.value) {
    try {
      state = JSON.parse(state);
    } catch {
      throw new Error('Enter valid JSON for the record, or switch to plain text.');
    }
  } else if (!state.trim() && !files.value.length) {
    throw new Error('Enter a record or attach an image or video.');
  }
  const entries = new Map();
  for (const q of questions.value) {
    const id = q.id.trim();
    if (!id || entries.has(id)) throw new Error('Give each question a unique name.');
    const item = { type: q.type, instructions: q.instructions.trim() || id };
    if (q.type !== 'noul') {
      const lines = q.criteria.split('\n').map((s) => s.trim()).filter(Boolean);
      if (!lines.length) throw new Error(`Add options or levels to “${id}”.`);
      if (q.type === 'score') item.criteria = lines;
      else {
        const options = new Map();
        for (const line of lines) {
          const [key, ...rest] = line.split('=');
          const name = key.trim();
          if (!name || options.has(name)) throw new Error(`Give each option in “${id}” a unique name.`);
          options.set(name, rest.join('=').trim() || name);
        }
        item.criteria = Object.fromEntries(options);
      }
    }
    entries.set(id, item);
  }
  return { model: model.value, state, questions: Object.fromEntries(entries) };
}

function attach(event) {
  files.value.push(...event.target.files);
  event.target.value = '';
}

function readFile(file, signal) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    const stop = () => reader.abort();
    signal.addEventListener('abort', stop);
    reader.onloadend = () => {
      signal.removeEventListener('abort', stop);
      if (reader.result) resolve(reader.result);
      else reject(new Error(`Could not read ${file.name}.`));
    };
    reader.readAsDataURL(file);
  });
}

async function run() {
  if (!selected.value || working.value) return;
  reset();
  const controller = new AbortController();
  pending = controller;
  const { signal } = controller;
  working.value = true;
  try {
    const body = buildRequest();
    for (const file of files.value) {
      const kind = file.type.startsWith('video/') ? 'videos' : 'images';
      (body[kind] ??= []).push(await readFile(file, signal));
      if (signal.aborted) return;
    }
    const response = await store.api.post('v1/systemone', body, { signal });
    if (signal.aborted) return;
    result.value = response;
    await nextTick();
    answers.value?.focus();
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (pending === controller) {
      working.value = false;
      pending = null;
    }
  }
}

const percent = new Intl.NumberFormat(undefined, { style: 'percent', maximumFractionDigits: 2 });
function probabilities(answer) {
  return answer.type === 'noul' ? { Yes: answer.noul, No: 1 - answer.noul } : answer.probabilities;
}
</script>

<template>
  <main class="layout">
    <aside class="side">
      <ModelPicker v-model="model" kind="decision" title="Decision model" @manage="emit('manage')" />
      <section aria-labelledby="record-h">
        <h2 id="record-h">Record</h2>
        <label class="inline"><input v-model="asJson" type="checkbox" /> Interpret as JSON</label>
        <textarea v-model="record" class="field" rows="5" aria-label="Record" :spellcheck="!asJson"></textarea>
        <label class="block">Attach images or videos
          <input type="file" accept="image/*,video/*" multiple @change="attach" />
        </label>
        <ul class="plain">
          <li v-for="(file, i) in files" :key="i" class="inline">
            <span>{{ file.name }}</span>
            <button class="link" :aria-label="`Remove ${file.name}`" @click="files.splice(i, 1)">Remove</button>
          </li>
        </ul>
        <button v-if="working" class="quiet" @click="reset">Cancel</button>
        <button v-else class="primary" :disabled="!selected" @click="run">Run decisions</button>
        <p v-if="working" class="status" role="status">Scoring all questions…</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
      </section>
    </aside>
    <section class="pane">
      <div class="stack">
        <section v-if="result" ref="answers" tabindex="-1" aria-labelledby="answers-h">
          <h2 id="answers-h">Answers</h2>
          <p class="hint">{{ result.model }} · {{ result.usage.input_tokens }} input tokens</p>
          <div v-for="(a, id) in result.answers" :key="id" class="answer">
            <strong>{{ id }}</strong>
            <span v-if="a.type === 'choice'">{{ a.choice }} · {{ percent.format(a.confidence) }} confidence</span>
            <span v-else-if="a.type === 'score'">Expected level {{ a.score }} of {{ Object.keys(a.legend).length - 1 }}</span>
            <span v-else>{{ percent.format(a.noul) }} probability of yes</span>
            <div v-for="(p, name) in probabilities(a)" :key="name" class="probability">
              <span>{{ name }}<template v-if="a.type === 'score'"> · {{ a.legend[name] }}</template></span>
              <div class="bar" aria-hidden="true"><div class="fill" :style="{ width: `${100 * p}%` }"></div></div>
              <span>{{ percent.format(p) }}</span>
            </div>
          </div>
        </section>
        <h2>Questions</h2>
        <p class="hint">Clef-2 scores all questions against the same record in one pass.</p>
        <fieldset v-for="(q, i) in questions" :key="q.key">
          <legend>Question {{ i + 1 }}</legend>
          <div class="row-actions wrap">
            <label class="inline">Name <input v-model="q.id" class="field" placeholder="Name" /></label>
            <label class="inline">Type
              <select v-model="q.type">
                <option value="choice">Choice</option>
                <option value="score">Score</option>
                <option value="noul">Yes or no</option>
              </select>
            </label>
            <button v-if="questions.length > 1" class="link" :aria-label="`Remove question ${i + 1}`" @click="questions.splice(i, 1)">Remove</button>
          </div>
          <label class="block">Question
            <textarea v-model="q.instructions" class="field" rows="2" placeholder="Uses the name if left blank"></textarea>
          </label>
          <label v-if="q.type !== 'noul'" class="block">
            {{ q.type === 'choice' ? 'Options, one per line' : 'Levels, one per line starting at 0' }}
            <textarea v-model="q.criteria" class="field" rows="3" :placeholder="q.type === 'choice' ? 'name = description' : 'Lowest level first'"></textarea>
            <span v-if="q.type === 'choice'" class="hint">Use a name alone or name = description.</span>
          </label>
        </fieldset>
        <div class="row-actions wrap"><button class="quiet" @click="questions.push(question())">Add question</button></div>
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack, .block { grid-template-columns: minmax(0, 1fr); }
fieldset { min-width: 0; border: 1px solid var(--line); border-radius: 4px; padding: 0.7rem 1rem 1rem; }
legend { font-weight: 650; padding: 0 0.3rem; }
input, .inline { min-width: 0; }
li, .answer { overflow-wrap: anywhere; }
.answer { margin: 0.8rem 0; padding-top: 0.6rem; border-top: 1px solid var(--line); }
.answer strong { margin-right: 0.6rem; }
.probability { display: grid; grid-template-columns: minmax(0, 1fr) 40% 5rem; gap: 0.5rem; align-items: center; margin-top: 0.35rem; }
.probability span:last-child { text-align: right; font-variant-numeric: tabular-nums; }
.bar { margin: 0; }
</style>
