<script setup>
import SettingsPanel from './SettingsPanel.vue';
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { store } from '../lib/native.js';
import ModelPicker from './ModelPicker.vue';
import TokenProbabilities from './TokenProbabilities.vue';

const emit = defineEmits(['manage']);
const model = computed({ get: () => store.chosen.language || '', set: (value) => { store.chosen.language = value; } });
const action = ref('tokenize');
const labels = { tokenize: 'Tokenize', detokenize: 'Detokenize', completions: 'Complete' };
const prompt = ref('');
const chat = ref(false);
const json = ref(false);
const suffix = ref('');
const ids = ref('');
const skip = ref(false);
const parse = ref(true);
const add = ref(false);
const batch = ref(false);
const echo = ref(false);
const settings = ref({ max_tokens: 64, n: 1 });
const fields = [
  ['max_tokens', 'Max tokens', 1], ['n', 'Choices per prompt', 1, 8], ['temperature', 'Temperature', 0, 2, 0.1],
  ['top_p', 'Top-p', 0, 1, 0.05], ['top_k', 'Top-k', 0], ['min_p', 'Min-p', 0, 1, 0.05],
  ['repetition_penalty', 'Repetition penalty', 0.01, null, 0.05], ['no_repeat_ngram_size', 'No repeat n-gram', 0],
  ['seed', 'Seed'], ['logprobs', 'Top log probabilities', 0, 20],
];
const stop = ref('');
const working = ref(false);
const error = ref('');
const result = shallowRef(null);
const raw = computed(() => action.value === 'completions' || (action.value === 'tokenize' && !chat.value));
let controller;

function reset() {
  controller?.abort();
  error.value = '';
  result.value = null;
}

watch([model, action], reset);
onBeforeUnmount(reset);

function request() {
  const body = { model: model.value };
  if (action.value === 'detokenize') {
    const list = ids.value.trim().replace(/^\[(.*)\]$/s, '$1').trim().split(/[\s,]+/);
    if (!list.every((item) => /^\d+$/.test(item) && Number(item) <= 0xffffffff)) throw new Error('Enter nonnegative integer IDs up to 4294967295.');
    return { ...body, tokens: list.map(Number), skip_special_tokens: skip.value };
  }
  if (action.value === 'tokenize') {
    body.return_token_strs = true;
    if (chat.value) {
      if (!json.value) body.messages = [{ role: 'user', content: prompt.value }];
      else {
        try { body.messages = JSON.parse(prompt.value); } catch { throw new Error('Enter a JSON array of chat messages.'); }
        if (!Array.isArray(body.messages)) throw new Error('Enter a JSON array of chat messages.');
      }
      return body;
    }
    body.add_special_tokens = parse.value && !suffix.value && add.value;
    body.parse_special = !!suffix.value || parse.value;
  } else {
    body.echo = echo.value;
    const sequences = stop.value.split('\n').filter(Boolean);
    if (sequences.length) body.stop = sequences;
    for (const [key, value] of Object.entries(settings.value)) if (Number.isFinite(value)) body[key] = value;
  }
  if (suffix.value) body.suffix = suffix.value;
  body.prompt = action.value === 'completions' && batch.value ? prompt.value.split('\n').filter(Boolean) : prompt.value;
  return body;
}

async function run() {
  if (working.value || !model.value) return;
  reset();
  working.value = true;
  controller = new AbortController();
  const { signal } = controller;
  try {
    const data = await store.api.post('v1/' + action.value, request(), { signal });
    if (signal.aborted) return;
    result.value = data;
    if (action.value === 'tokenize') ids.value = data.tokens.join(', ');
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    working.value = false;
    controller = null;
  }
}
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model" label="Model and task">
      <ModelPicker v-model="model" kind="language" title="Language model" @manage="emit('manage')" />
      <section>
        <h2>Text tools</h2>
        <label class="block">Action
          <select class="field" v-model="action">
            <option value="tokenize">Tokenize text</option>
            <option value="detokenize">Decode token IDs</option>
            <option value="completions">Complete raw prompts</option>
          </select>
        </label>
        <template v-if="action === 'tokenize'">
          <label class="inline"><input type="checkbox" v-model="chat" /> Apply chat template</label>
          <label v-if="chat" class="inline"><input type="checkbox" v-model="json" /> Read messages as JSON</label>
          <template v-else-if="!suffix">
            <label class="inline"><input type="checkbox" v-model="parse" /> Recognize special tokens</label>
            <label v-if="parse" class="inline"><input type="checkbox" v-model="add" /> Add special tokens</label>
          </template>
        </template>
        <label v-else-if="action === 'detokenize'" class="inline"><input type="checkbox" v-model="skip" /> Skip special tokens</label>
        <template v-else>
          <label class="inline"><input type="checkbox" v-model="batch" /> One prompt per line (up to 32)</label>
          <label class="inline"><input type="checkbox" v-model="echo" /> Include prompt in output</label>
          <label v-for="[key, label, min, max, step] in fields" :key="key" class="inline">{{ label }}
            <input class="num" type="number" :min="min" :max="max" :step="step" v-model="settings[key]" placeholder="default" />
          </label>
          <label class="block">Stop sequences, one per line<textarea class="field" rows="2" v-model="stop"></textarea></label>
        </template>
      </section>
    </SettingsPanel>
    <section class="pane" aria-label="Text tools">
      <div class="stack">
        <h2>{{ labels[action] }}</h2>
        <label v-if="action === 'detokenize'" class="block">Token IDs
          <textarea class="field mono" rows="5" spellcheck="false" v-model="ids" placeholder="Separate IDs with commas or spaces"></textarea>
        </label>
        <label v-else class="block">{{ raw ? 'Prompt' : json ? 'Chat messages' : 'User message' }}
          <textarea class="field" rows="5" v-model="prompt" spellcheck="false"></textarea>
        </label>
        <label v-if="raw" class="block">Suffix (optional)
          <textarea class="field" rows="2" v-model="suffix" placeholder="Text after the gap, for models with fill-in-the-middle support"></textarea>
        </label>
        <div>
          <button v-if="working" class="quiet" @click="reset">Cancel</button>
          <button v-else class="primary" :disabled="!model" @click="run">{{ labels[action] }}</button>
        </div>
        <p v-if="working" role="status" class="working">Running…</p>
        <p v-if="error" role="alert" class="error">{{ error }}</p>
        <template v-if="result">
          <template v-if="action === 'tokenize'">
            <p role="status">{{ result.count }} tokens · Context length {{ result.max_model_len }}</p>
            <label class="block">Token IDs<textarea class="field mono" readonly rows="3" :value="ids"></textarea></label>
            <div><button type="button" class="quiet" @click="action = 'detokenize'">Decode these IDs</button></div>
            <label class="block">Vocabulary spellings (JSON)<textarea class="field mono" readonly rows="4" :value="JSON.stringify(result.token_strs)"></textarea></label>
          </template>
          <pre v-else-if="action === 'detokenize'" role="status">{{ result.content }}</pre>
          <template v-else>
            <p role="status">{{ result.usage.prompt_tokens }} prompt tokens · {{ result.usage.completion_tokens }} generated</p>
            <section v-for="c in result.choices" :key="c.index">
              <h3>Completion {{ c.index + 1 }} · {{ c.finish_reason }}</h3>
              <pre>{{ c.text }}</pre>
              <TokenProbabilities v-if="c.logprobs?.tokens?.length" :scores="c.logprobs" />
            </section>
          </template>
        </template>
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack, .block { grid-template-columns: minmax(0, 1fr); }
pre { white-space: pre-wrap; overflow-wrap: anywhere; }
</style>
