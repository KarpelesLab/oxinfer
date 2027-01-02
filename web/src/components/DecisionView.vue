<script setup>
import ImageTokens, { imageTokenIssue } from './ImageTokens.vue';
// Clef-2 evaluates several questions per record. Jeff, JEV and GEV return one distribution.
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue';
import { modelsOf, store } from '../lib/native.js';
import FileSource from './FileSource.vue';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage']);
const model = computed({ get: () => store.chosen.decision || '', set: (id) => (store.chosen.decision = id) });
const current = computed(() => modelsOf('decision').find((m) => m.id === model.value));
const selected = computed(() => Boolean(current.value));
const choiceOnly = computed(() => current.value?.capabilities?.includes('choice'));
const single = computed(() => choiceOnly.value || current.value?.capabilities?.includes('text'));
const limit = computed(() => choiceOnly.value ? current.value.max_options || 255 : 256);
const decision = ref({
  kind: 'choice', question: 'Which team should handle the message?', options: 'Billing\nTechnical support', strategy: '',
});
const options = computed(() => decision.value.options.split('\n').map((s) => s.trim()).filter(Boolean));
const record = ref('Our checkout started returning errors and orders are blocked.');
const asJson = ref(false);
const files = ref([]);
const imageTokens = ref('');
const recordTokens = ref('');
const stateTokens = ref('');
const hasImage = computed(() => !choiceOnly.value && files.value.some(f => f.type.startsWith('image/')));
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
watch(single, () => { files.value = files.value.filter((f) => !f.type.startsWith('video/')); });
watch(choiceOnly, (only) => { if (only) files.value = []; });
// Polling can replace every model object while a decision is in flight.
watch([model, selected, single, choiceOnly, decision, record, asJson, files, questions, imageTokens, recordTokens, stateTokens], reset, { deep: true });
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
    throw new Error(choiceOnly.value ? 'Enter a record.' : 'Enter a record or attach an image or video.');
  }
  if (hasImage.value && imageTokenIssue(imageTokens.value)) throw new Error(imageTokenIssue(imageTokens.value));
  const budget = hasImage.value && imageTokens.value ? { max_soft_tokens: imageTokens.value } : null;
  if (single.value) {
    const { question, strategy } = decision.value;
    const kind = choiceOnly.value ? 'choice' : decision.value.kind;
    if (choiceOnly.value && state && typeof state === 'object' && !Array.isArray(state) && !Object.keys(state).length) {
      throw new Error('Include at least one field in the JSON record.');
    }
    if (!question.trim()) throw new Error('Enter a question.');
    const body = { model: model.value, state, kind, question: question.trim() };
    if (budget) body.attachments = budget;
    if (kind === 'choice') {
      const min = choiceOnly.value ? 1 : 2;
      if (options.value.length < min || options.value.length > limit.value) {
        throw new Error(`Enter ${min} to ${limit.value} choices, one per line.`);
      }
      body.options = options.value;
      if (!choiceOnly.value && options.value.length > 16 && strategy) body.strategy = strategy;
    }
    return body;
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
  const body = { model: model.value, state, questions: Object.fromEntries(entries), ...budget };
  if (recordTokens.value !== '') {
    if (!Number.isSafeInteger(recordTokens.value) || recordTokens.value < 1) throw new Error('Choose a positive whole number of tokens per record.');
    body.max_length = recordTokens.value;
  }
  if (stateTokens.value !== '') {
    if (!Number.isSafeInteger(stateTokens.value) || stateTokens.value < 0) throw new Error('Choose a nonnegative whole number of state tokens.');
    body.max_state_tokens = stateTokens.value;
  }
  return body;
}

function attach(event) {
  files.value.push(...event.target.files);
  event.target.value = '';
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
    const images = [];
    for (const file of files.value) {
      const kind = file.type.startsWith('video/') ? 'videos' : 'images';
      if (single.value && kind === 'videos') throw new Error('This model accepts images only.');
      const value = await store.api.files.dataUrl(file, signal);
      if (single.value) images.push({ image: value });
      else (body[kind] ??= []).push(value);
      if (signal.aborted) return;
    }
    if (images.length) body.state = [...images, body.state];
    const response = await store.api.post(single.value ? 'v1/decide' : 'v1/systemone', body, { signal });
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
        <p v-if="choiceOnly" class="hint">Use text or JSON. Put the latest message in the last field of a JSON object.</p>
        <label v-else class="block">{{ single ? 'Attach images' : 'Attach images or videos' }}
          <input type="file" :accept="single ? 'image/*' : 'image/*,video/*'" multiple @change="attach" />
        </label>
        <FileSource target="decision" v-if="!choiceOnly" :accept="single ? 'image' : 'image,video'" @pick="files.push($event)" />
        <ul class="plain">
          <li v-for="(file, i) in files" :key="i" class="inline">
            <span>{{ file.name }}</span>
            <button class="link" :aria-label="`Remove ${file.name}`" @click="files.splice(i, 1)">Remove</button>
          </li>
        </ul>
        <ImageTokens v-if="hasImage" v-model="imageTokens" />
        <details v-if="!single" class="more">
          <summary>Record limits</summary>
          <label class="inline">Tokens per record <input type="number" class="num" v-model="recordTokens" min="1" placeholder="16384" /></label>
          <label class="inline">State tokens <input type="number" class="num" v-model="stateTokens" min="0" placeholder="auto" /></label>
          <p class="hint">Clef truncates the state to fit the questions and answers. Set state tokens to 0 to score without the record text.</p>
        </details>
        <button v-if="working" class="quiet" @click="reset">Cancel</button>
        <button v-else class="primary" :disabled="!selected" @click="run">Run decisions</button>
        <p v-if="working" class="status" role="status">Scoring…</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
      </section>
    </aside>
    <section class="pane">
      <div class="stack">
        <section v-if="result" ref="answers" tabindex="-1" aria-labelledby="answers-h">
          <h2 id="answers-h">Answers</h2>
          <p class="hint">{{ result.model }} · {{ result.usage.input_tokens ?? result.usage.prompt_tokens }} input tokens<template v-if="result.adaptation"> · {{ result.adaptation }}</template></p>
          <div v-if="single" class="answer">
            <strong>{{ result.choice }}</strong>{{ percent.format(result.confidence ?? result.probabilities[result.choice_index]) }} confidence
            <div v-for="(p, i) in result.probabilities" :key="i" class="probability">
              <span>{{ result.options[i] }}</span>
              <div class="bar" aria-hidden="true"><div class="fill" :style="{ width: `${100 * p}%` }"></div></div>
              <span>{{ percent.format(p) }}</span>
            </div>
          </div>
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
        <template v-if="single">
          <h2>Question</h2>
          <p v-if="choiceOnly" class="hint">Choose from up to {{ limit }} options, for example tool names with short descriptions. No tool runs automatically.</p>
          <label v-else class="inline">Type
            <select v-model="decision.kind">
              <option value="choice">Choice</option>
              <option value="score">Score (0 to 5)</option>
              <option value="noul">Yes or no</option>
            </select>
          </label>
          <label class="block">Question
            <textarea v-model="decision.question" class="field" rows="2"></textarea>
          </label>
          <template v-if="choiceOnly || decision.kind === 'choice'">
            <label class="block">Options, one per line
              <textarea v-model="decision.options" class="field" rows="5"></textarea>
            </label>
            <label v-if="!choiceOnly && options.length > 16" class="block">Strategy for more than 16 choices
              <select v-model="decision.strategy" class="field">
                <option value="">Model default</option>
                <option value="tournament">Tournament</option>
                <option value="single">Single pass (requires wide labels)</option>
              </select>
            </label>
          </template>
        </template>
        <template v-else>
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
        </template>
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
