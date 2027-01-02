<script setup>
import SettingsPanel from './SettingsPanel.vue';
import { computed, inject, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { readCompletion } from '../lib/completion.js';
import { store } from '../lib/native.js';
import ModelPicker from './ModelPicker.vue';
import TokenList from './TokenList.vue';
import TextActions from './TextActions.vue';
import CopyText from './CopyText.vue';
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
const countOnly = ref(false);
const idPrompt = ref(false);
const idSuffix = ref('');
const useIds = computed(() => action.value === 'detokenize' || (action.value === 'completions' && idPrompt.value));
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
const live = ref(false);
const canStream = computed(() => !batch.value && (settings.value.n === 1 || settings.value.n === ''));
const streaming = ref(false);
const preview = ref('');
const stage = ref('');
const working = ref(false);
const error = ref('');
const result = shallowRef(null);
const raw = computed(() => action.value === 'completions' || (action.value === 'tokenize' && !chat.value));
let controller;

function reset() {
  controller?.abort();
  preview.value = stage.value = '';
  streaming.value = false;
  error.value = '';
  result.value = null;
}

watch([model, action], reset);
onBeforeUnmount(reset);

function parseIds(text) {
  const list = text.trim().replace(/^\[(.*)\]$/s, '$1').trim().split(/[\s,]+/);
  if (!list.every(item => /^\d+$/.test(item) && Number(item) <= 0xffffffff)) {
    throw new Error('Enter nonnegative integer IDs up to 4294967295.');
  }
  return list.map(Number);
}

function selectIds(target, selection) {
  ids.value = selection;
  if (target === 'completions') {
    idPrompt.value = true;
    batch.value = false;
    // Tokenization may have already applied a suffix and its control tokens.
    idSuffix.value = '';
  }
  action.value = target;
}

const incoming = inject('openingText', null);
if (incoming?.value?.target === 'text') {
  selectIds(incoming.value.action, incoming.value.text);
  incoming.value = null;
}

function request() {
  const body = { model: model.value };
  if (action.value === 'detokenize') {
    return { ...body, tokens: parseIds(ids.value), skip_special_tokens: skip.value };
  }
  if (action.value === 'tokenize') {
    if (countOnly.value) body.count_only = true;
    else body.return_token_strs = true;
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
    if (live.value && canStream.value) {
      body.stream = true;
      body.stream_options = { include_usage: true, progress: true };
    }
    body.echo = echo.value;
    const sequences = stop.value.split('\n').filter(Boolean);
    if (sequences.length) body.stop = sequences;
    for (const [key, value] of Object.entries(settings.value)) if (Number.isFinite(value)) body[key] = value;
  }
  const after = useIds.value ? idSuffix.value : suffix.value;
  if (after) body.suffix = after;
  const input = useIds.value ? ids.value : prompt.value;
  if (action.value === 'completions' && batch.value) {
    const lines = input.split('\n').filter(Boolean);
    if (!lines.length || lines.length > 32) throw new Error('Enter between 1 and 32 prompts, one per line.');
    body.prompt = useIds.value ? lines.map(parseIds) : lines;
  } else body.prompt = useIds.value ? parseIds(input) : input;
  return body;
}

async function run() {
  if (working.value || !model.value) return;
  reset();
  working.value = true;
  controller = new AbortController();
  const { signal } = controller;
  try {
    const body = request();
    const path = 'v1/' + action.value;
    let data;
    if (body.stream) {
      streaming.value = true;
      const response = await store.api.raw(path, { method: 'POST', json: body, signal });
      data = await readCompletion(response, signal, text => {
        if (streaming.value) {
          preview.value = text;
          stage.value = '';
        }
      }, message => { if (!signal.aborted) stage.value = message; });
    } else data = await store.api.post(path, body, { signal });
    if (signal.aborted) return;
    result.value = data;
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
    if (streaming.value && preview.value) {
      result.value = { choices: [{ index: 0, text: preview.value, finish_reason: signal.aborted ? 'stopped' : 'interrupted' }] };
    }
  } finally {
    preview.value = stage.value = '';
    streaming.value = false;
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
          <label class="inline"><input type="checkbox" v-model="countOnly" /> Count only</label>
          <label class="inline"><input type="checkbox" v-model="chat" /> Apply chat template</label>
          <label v-if="chat" class="inline"><input type="checkbox" v-model="json" /> Read messages as JSON</label>
          <template v-else-if="!suffix">
            <label class="inline"><input type="checkbox" v-model="parse" /> Recognize special tokens</label>
            <label v-if="parse" class="inline"><input type="checkbox" v-model="add" /> Add special tokens</label>
          </template>
        </template>
        <label v-else-if="action === 'detokenize'" class="inline"><input type="checkbox" v-model="skip" /> Skip special tokens</label>
        <template v-else>
          <label class="inline"><input type="checkbox" v-model="idPrompt" /> Use token IDs</label>
          <label class="inline"><input type="checkbox" v-model="batch" /> One prompt per line (up to 32)</label>
          <label class="inline"><input type="checkbox" v-model="live" :disabled="!canStream || working" /> Show text while generating</label>
          <p v-if="!canStream" class="hint">Streaming needs one prompt and one choice.</p>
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
        <label v-if="useIds" class="block">Token IDs
          <textarea class="field mono" rows="5" spellcheck="false" v-model="ids" placeholder="Separate IDs with commas or spaces"></textarea>
        </label>
        <label v-else class="block">{{ raw ? 'Prompt' : json ? 'Chat messages' : 'User message' }}
          <textarea class="field" rows="5" v-model="prompt" spellcheck="false"></textarea>
        </label>
        <label v-if="raw" class="block">Suffix (optional)
          <textarea v-if="useIds" class="field" rows="2" v-model="idSuffix" placeholder="Text to insert after the gap"></textarea>
          <textarea v-else class="field" rows="2" v-model="suffix" placeholder="Text after the gap, for models with fill-in-the-middle support"></textarea>
        </label>
        <div>
          <button v-if="working" class="quiet" @click="controller?.abort()">{{ preview ? 'Stop' : 'Cancel' }}</button>
          <button v-else class="primary" :disabled="!model" @click="run">{{ labels[action] }}</button>
        </div>
        <p v-if="working" role="status" class="working">{{ stage || (streaming ? 'Completing…' : 'Running…') }}</p>
        <pre v-if="preview" dir="auto">{{ preview }}</pre>
        <p v-if="error" role="alert" class="error">{{ error }}</p>
        <template v-if="result">
          <template v-if="action === 'tokenize'">
            <p role="status">{{ result.count }} tokens · Context length {{ result.max_model_len }}<template v-if="result.max_model_len > 0"> · {{ Math.abs(result.max_model_len - result.count) }} {{ result.max_model_len >= result.count ? 'remaining' : 'over limit' }}</template>
            </p>
            <TokenList v-if="result.tokens?.length" :data="result" @use="selectIds" />
          </template>
          <template v-else-if="action === 'detokenize'">
            <pre role="status">{{ result.content }}</pre>
            <div class="row-actions wrap">
              <CopyText :text="result.content" />
              <TextActions :text="result.content" />
            </div>
          </template>
          <template v-else>
            <p v-if="result.usage" role="status">{{ result.usage.prompt_tokens }} prompt tokens · {{ result.usage.completion_tokens }} generated
              <template v-if="result.usage.prompt_tokens_details?.cached_tokens"> · {{ result.usage.prompt_tokens_details.cached_tokens }} cached</template>
            </p>
            <section v-for="c in result.choices" :key="c.index">
              <h3>Completion {{ c.index + 1 }} · {{ c.finish_reason }}</h3>
              <pre dir="auto">{{ c.text }}</pre>
              <div class="row-actions wrap">
                <CopyText :text="c.text" />
                <TextActions :text="c.text" />
              </div>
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
