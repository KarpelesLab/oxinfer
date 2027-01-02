<script setup>
import CallbackStatus from './CallbackStatus.vue';
import { computed, nextTick, ref, shallowRef, watch } from 'vue';
import { modelsOf, store, saveBlob } from '../lib/native.js';
import { callbackIssue, running, submissionError } from '../lib/jobs.js';
import { responseId, useBackgroundJobs } from '../lib/backgroundJobs.js';
import CopyText from './CopyText.vue';
import DraftInsert from './DraftInsert.vue';
import ImageTokens, { imageTokenIssue } from './ImageTokens.vue';
import JobCallback from './JobCallback.vue';
import MediaInput from './MediaInput.vue';
import ResponseInputs from './ResponseInputs.vue';
import Reply from './Reply.vue';
import ReplyFormat, { defaultSchema, replyFormat } from './ReplyFormat.vue';
import { samplingFields, samplingIssue } from '../lib/sampling.js';
import SettingsPanel from './SettingsPanel.vue';
import TextActions from './TextActions.vue';
import TokenProbabilities from './TokenProbabilities.vue';

const emit = defineEmits(['manage', 'busy']);
const { jobs, job, selected, active, full, signal, remember, resume, update, forget } = useBackgroundJobs(store.api, 'response');
const models = computed(() => modelsOf('responses'));
const model = computed({ get: () => store.chosen.responses || '', set: id => { store.chosen.responses = id; } });
const current = computed(() => models.value.find(m => m.id === model.value));
const canThink = computed(() => current.value?.capabilities?.includes('thinking'));
const draft = ref(null);
const result = ref(null);
const input = ref('');
const attachments = shallowRef([]);
const caps = computed(() => current.value?.capabilities);
const media = computed(() => ['text', ...['image', 'video', 'audio'].filter(k => !caps.value?.length || caps.value.includes(k + '-input'))]);
const hasImage = computed(() => attachments.value.some(file => file.type.startsWith('image/')));
const canCrop = computed(() => hasImage.value && /minicpm[-_ ]?o|gemma[-_ ]?3[-_ ]/i.test([current.value?.source, model.value].join(' ')));
const detail = ref(false);
const imageTokens = ref('');
const instructions = ref('');
const effort = ref('');
const limit = ref(1024);
const temperature = ref('');
const seed = ref('');
const inspect = ref(false);
const candidates = ref(3);
const sampling = ref({});
const stops = ref('');
const sequences = computed(() => stops.value.split('\n').filter(Boolean));
const format = ref('');
const schema = ref(defaultSchema);
const structured = computed(() => {
  try { return { format: replyFormat(format.value, schema.value, true) }; }
  catch (e) { return { error: e.message }; }
});
const callback = ref(null);
const previous = ref('');
const parent = computed(() => jobs.value.find(j => j.id === previous.value));
const lookup = ref('');
const working = ref('');
const error = ref('');
const restoreError = ref('');
const count = ref(null);

watch(models, list => {
  if (model.value) return;
  model.value = (list.find(m => m.id === store.chosen.chat) || list.find(m => m.loaded) || list[0])?.id;
}, { immediate: true });
watch([model, previous], () => { callback.value = null; });
watch(parent, p => { if (!p) previous.value = ''; });
watch(active, busy => emit('busy', busy));
const issue = computed(() => {
  const unsupported = attachments.value.find(file => !media.value.includes(file.type.split('/')[0]));
  if (unsupported) return 'Remove ' + unsupported.name + ' or choose a model that accepts this file type. Text files must use UTF-8.';
  if (hasImage.value && imageTokenIssue(imageTokens.value)) return imageTokenIssue(imageTokens.value);
  if (!Number.isSafeInteger(limit.value) || limit.value < 1) return 'Set a positive token limit.';
  if (current.value?.context_length && limit.value >= current.value.context_length) return 'Leave room for input in the context.';
  if (temperature.value !== '' && (!Number.isFinite(temperature.value) || temperature.value < 0 || temperature.value > 2)) return 'Choose a temperature from 0 to 2.';
  if (seed.value !== '' && (!Number.isSafeInteger(seed.value) || seed.value < 0)) return 'Use a nonnegative safe integer for the seed.';
  if (inspect.value && (!Number.isInteger(candidates.value) || candidates.value < 0 || candidates.value > 20)) {
    return 'Choose a whole number of top candidates from 0 to 20.';
  }
  return structured.value.error || samplingIssue(sampling.value, sequences.value);
});
const ready = computed(() => current.value && input.value.trim() && !working.value && !issue.value);
const request = computed(() => ({
  model: model.value, input: input.value, instructions: instructions.value || undefined,
  previous_response_id: previous.value || undefined, max_output_tokens: limit.value,
  temperature: temperature.value === '' ? undefined : temperature.value,
  seed: seed.value === '' ? undefined : seed.value,
  reasoning: canThink.value && effort.value ? { effort: effort.value } : undefined,
  top_logprobs: inspect.value ? candidates.value : undefined,
  ...Object.fromEntries(Object.entries(sampling.value).filter(([, value]) => Number.isFinite(value))),
  stop: sequences.value.length ? sequences.value : undefined,
  text: structured.value.format ? structured.value : undefined,
  max_soft_tokens: hasImage.value && imageTokens.value || undefined,
  pan_and_scan: canCrop.value && detail.value || undefined,
  // Keep counting and submission on the addressed server. Counting
  // renders the same local prompt without creating a stored response.
  store: true,
}));
watch([request, attachments], () => { count.value = null; error.value = ''; });
// Build identical ordered parts for token counting and generation. Avoid
// keeping encoded media or original filenames in the tab's job history.
async function withFiles(body, files) {
  if (!files.length) return body;
  const content = [];
  for (const file of files) {
    const kind = file.type.split('/')[0];
    const type = kind === 'text' ? 'input_file' : 'input_' + kind;
    const data = await store.api.files.dataUrl(file, signal);
    if (data.startsWith('file-')) content.push({ type, file_id: data });
    else if (kind === 'text') content.push({ type, file_data: data });
    else if (kind === 'audio') content.push({ type: 'audio_url', audio_url: data });
    else content.push({ type, [kind + '_url']: data });
  }
  content.push({ type: 'input_text', text: body.input });
  return { ...body, input: [{ role: 'user', content }] };
}

async function submit(countOnly) {
  if (!ready.value || (!countOnly && (full.value || callbackIssue(callback.value)))) return;
  const original = request.value;
  const files = attachments.value;
  const unchanged = () => original === request.value && files === attachments.value;
  const notify = !countOnly && callback.value?.trim();
  working.value = countOnly ? 'count' : 'start';
  error.value = '';
  try {
    if (!countOnly) callback.value = null;
    const body = await withFiles(original, files);
    if (countOnly) {
      const result = await store.api.post('v1/responses/input_tokens', body, { signal });
      if (unchanged()) count.value = result.input_tokens;
    } else {
      const data = await store.api.post('v1/responses', { ...body, background: true, callback_url: notify || undefined }, { signal });
      remember(data, original.input);
      reveal();
      if (unchanged()) {
        attachments.value = [];
        input.value = '';
        previous.value = '';
      }
    }
  } catch (e) {
    if (!signal.aborted) error.value = submissionError(e, notify);
  } finally {
    working.value = '';
  }
}
async function open() {
  if (working.value || !responseId(lookup.value.trim())) return;
  working.value = 'open';
  restoreError.value = '';
  try {
    await resume(lookup.value.trim());
    reveal();
    lookup.value = '';
  } catch (e) {
    if (!signal.aborted) restoreError.value = e.message;
  } finally {
    working.value = '';
  }
}
function reveal() {
  nextTick(() => result.value?.scrollIntoView({ block: 'nearest' }));
}
function useDraft(text, { append, files = [], model: source }) {
  input.value = text;
  attachments.value = append ? [...attachments.value, ...files] : files;
  if (append) return;
  previous.value = '';
  if (models.value.some(m => m.id === source)) model.value = source;
}
function reuseText(text) {
  if (working.value) return;
  if ((input.value || previous.value || attachments.value.length) && !window.confirm('Replace your current draft, remove attachments and start a new conversation?')) return;
  attachments.value = [];
  previous.value = '';
  input.value = text;
  nextTick(() => draft.value?.focus());
}
function continueFrom(row) {
  previous.value = row.id;
  if (models.value.some(m => m.id === row.data.model)) model.value = row.data.model;
  nextTick(() => draft.value?.focus());
}
function remove(row) {
  if (window.confirm('Delete this response and its input from the server? Follow-ups retain their own history.')) update(row, 'delete');
}

const data = computed(() => job.value?.data);
const usage = computed(() => data.value?.usage);
const output = computed(() => data.value?.output || []);
const calls = computed(() => output.value.filter(item => item.type === 'function_call'));
const answer = computed(() => output.value.filter(item => item.type === 'message').flatMap(item => item.content || []).filter(p => p.type === 'output_text'));
const text = computed(() => answer.value.map(p => p.text).join(''));
const json = computed(() => ['json_object', 'json_schema'].includes(data.value?.text?.format?.type));
const validJson = computed(() => {
  if (!json.value || !text.value) return false;
  try { JSON.parse(text.value); return true; } catch { return false; }
});
function save() {
  // Preserve number precision and original whitespace.
  const type = validJson.value ? 'application/json' : 'text/plain';
  saveBlob(new Blob([text.value], { type }), validJson.value ? 'reply.json' : 'reply.txt');
}
const scores = computed(() => answer.value.flatMap(p => p.logprobs || []));
const reasoning = computed(() => output.value.filter(item => item.type === 'reasoning').flatMap(item => item.content || []).map(p => p.text).join(''));
const statuses = { queued: 'Queued', in_progress: 'Writing', completed: 'Complete', incomplete: 'Token limit reached', cancelled: 'Cancelled', failed: 'Failed' };
</script>

<template>
  <main class="layout" aria-label="Background replies">
    <SettingsPanel :summary="model" :required="!current || !!issue">
      <section>
        <h2>Model on this server</h2>
        <label v-if="models.length" class="block">
          <select class="field" aria-label="Local language model" v-model="model" :disabled="!!working">
            <option v-if="!current" :value="model" disabled>{{ model }} (unavailable)</option>
            <option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}{{ m.loaded ? ' (loaded)' : '' }}</option>
          </select>
        </label>
        <p v-else class="hint">No local language model is available.
          <button v-if="store.status.role !== 'user'" class="link" type="button" @click="emit('manage')">Open Models</button>
        </p>
        <p class="hint">Stored replies run here. For a model on a cluster peer, open that server directly.</p>
      </section>
      <section v-if="current">
        <h2>Reply settings</h2>
        <label class="inline">Max tokens <input type="number" v-model="limit" class="num" min="1" /></label>
        <label class="inline">Temperature <input type="number" v-model="temperature" class="num" min="0" max="2" step="0.1" placeholder="default" /></label>
        <label class="inline">Seed <input type="number" v-model="seed" class="num" min="0" placeholder="random" /></label>
        <label v-if="canThink" class="inline">Reasoning
          <select v-model="effort">
            <option value="">Default</option>
            <option v-for="level in ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']" :key="level">{{ level }}</option>
          </select>
        </label>
        <label class="inline"><input type="checkbox" v-model="inspect" /> Include token probabilities</label>
        <template v-if="inspect">
          <label class="inline">Top candidates per token <input type="number" class="num" v-model="candidates" min="0" max="20" /></label>
          <p class="hint">Use 0 for just the chosen tokens. Extra scores can slow generation.</p>
        </template>
        <details class="more">
          <summary>Sampling and output</summary>
          <label v-for="[key, label, min, max, step] in samplingFields" :key="key" class="inline">{{ label }}
            <input class="num" type="number" :min="min" :max="max" :step="step" v-model="sampling[key]" placeholder="default" />
          </label>
          <label class="block">Stop sequences, one per line<textarea v-model="stops" class="field" rows="2"></textarea></label>
          <ReplyFormat v-model:format="format" v-model:schema="schema" />
          <p v-if="format" class="hint">A stop sequence or token limit can cut off the JSON reply.</p>
        </details>
        <label class="block">Instructions<textarea v-model="instructions" class="field" rows="3" placeholder="Optional system message" /></label>
      </section>
    </SettingsPanel>
    <section class="pane">
      <div class="stack">
        <section>
          <h2>Background replies</h2>
          <p class="hint">The server keeps working after you close this tab. <strong>Copy the response ID first</strong> to return with the same server and key.</p>
          <details>
            <summary>How storage works</summary>
            <p class="hint">The server stores prompts, attachments and replies in memory. A restart clears them. As space runs out the oldest finished replies expire first. Anyone sharing your key and an ID can read that reply. This tab keeps up to 32 jobs until reload.</p>
          </details>
        </section>
        <DraftInsert target="responses" :draft="input" :occupied="!!previous || attachments.length > 0" @insert="useDraft" />
        <div v-if="parent" class="continuing">
          <strong>Following up on {{ parent.id }}</strong>
          <p class="hint">The server includes the previous conversation. Check the current model, instructions and settings before submitting.</p>
          <button class="link" type="button" :disabled="!!working" @click="previous = ''">Start fresh</button>
        </div>
        <label class="block">{{ previous ? 'Follow-up' : 'Prompt' }}
          <textarea v-model="input" ref="draft" rows="4" class="field" placeholder="Ask a question…" :disabled="working === 'start'" />
        </label>
        <fieldset v-if="current || attachments.length" class="attachments" :disabled="!!working">
          <MediaInput v-model="attachments" target="responses" label="Attachments (optional)" multiple :accept="media.join(',')" />
          <p class="hint"><template v-if="caps?.length">Accepts {{ media.join(', ') }}.</template>
            <template v-else>Media support will be checked when the model loads.</template>
            Text files must use UTF-8.</p>
          <p v-if="attachments.length" class="hint">The server keeps a copy of each attachment with this reply and its follow-ups, even after a temporary file expires.</p>
          <ImageTokens v-if="hasImage" v-model="imageTokens" />
          <label v-if="canCrop" class="inline"><input type="checkbox" v-model="detail" /> Include detail crops</label>
        </fieldset>
        <JobCallback v-model="callback" :disabled="!!working" />
        <div class="row-actions wrap">
          <button type="button" class="primary" :disabled="!ready || full || !!callbackIssue(callback)" @click="submit(false)">
            {{ working === 'start' ? 'Starting…' : 'Run in background' }}
          </button>
          <button class="link" type="button" :disabled="!ready" title="Count this prompt with any previous turns. This can load the model." @click="submit(true)">
            {{ working === 'count' ? 'Counting…' : 'Count tokens' }}
          </button>
          <span v-if="count != null" role="status">{{ count }} input tokens<template v-if="current?.context_length"> of {{ current.context_length }}</template></span>
        </div>
        <p v-if="issue || error" class="error" role="alert">{{ issue || error }}</p>
        <p v-if="full" class="hint">Forget a job in this tab before starting another.</p>
        <form class="lookup" @submit.prevent="open">
          <input aria-label="Response ID" v-model="lookup" class="field" type="text" autocomplete="off" autocapitalize="none" spellcheck="false"
            :disabled="working === 'open'" placeholder="Response ID · resp_…" @input="restoreError = ''" />
          <button type="submit" class="quiet" :disabled="!!working || !responseId(lookup.trim())">{{ working === 'open' ? 'Opening…' : 'Open by ID' }}</button>
        </form>
        <p v-if="lookup.trim() && !responseId(lookup.trim())" class="hint">Use resp_ followed by 32 lowercase hexadecimal characters.</p>
        <p v-if="restoreError" class="error" role="alert">{{ restoreError }}</p>
        <label v-if="jobs.length > 1" class="block">Jobs in this tab
          <select class="field" v-model="selected" aria-label="Jobs in this tab">
            <option v-for="row in jobs" :value="row.id" :key="row.id">{{ statuses[row.data.status] }} · {{ row.data.model }} · {{ row.id.slice(-8) }} {{ row.summary }}</option>
          </select>
        </label>
        <article ref="result" v-if="job" :key="selected" aria-label="Selected job" class="stack">
          <div class="row-actions wrap">
            <strong role="status">{{ statuses[data.status] }}</strong>
            <CallbackStatus :job="data" />
            <span>{{ data.model }}</span>
            <button v-if="running(data)" type="button" class="quiet" :disabled="job.operation === 'cancel'" @click="update(job, 'cancel')">
              {{ job.operation === 'cancel' ? 'Cancelling…' : 'Cancel job' }}
            </button>
          </div>
          <div class="row-actions wrap">
            <code>{{ job.id }}</code>
            <CopyText :text="job.id" label="Copy response ID" caption="Copy ID" />
          </div>
          <p v-if="job.summary" dir="auto">{{ job.summary }}</p>
          <ResponseInputs :id="job.id" :disabled="!!working" @use="reuseText" />
          <p v-if="job.error || data.error" role="alert" class="error">{{ job.error || data.error.message }}</p>
          <details v-if="reasoning">
            <summary>Reasoning</summary>
            <p>{{ reasoning }}</p>
          </details>
          <template v-if="text && json">
            <p class="hint">{{ validJson ? 'JSON reply' : 'This reply is incomplete or invalid JSON. You can save the raw text.' }}</p>
            <pre class="out mono">{{ text }}</pre>
          </template>
          <Reply v-else-if="text" :text="text" />
          <p v-if="calls.length" class="hint">This response requested a tool call. Supply tool results through the API to continue.</p>
          <p v-else-if="!text && ['completed', 'incomplete'].includes(data.status)" class="hint">No visible reply.</p>
          <TokenProbabilities v-if="scores.length" :scores="scores" />
          <p v-if="usage" class="hint">{{ usage.input_tokens }} input tokens · {{ usage.input_tokens_details?.cached_tokens || 0 }} cached · {{ usage.output_tokens }} generated</p>
          <p v-if="usage?.host_fallback" class="hint warn-text">CPU fallback · {{ usage.host_fallback }}</p>
          <div class="row-actions wrap">
            <button v-if="!calls.length && ['completed', 'incomplete'].includes(data.status)" class="quiet" type="button" :disabled="!!working || !!job.operation" @click="continueFrom(job)">Follow up</button>
            <CopyText v-if="text" label="Copy reply" caption="Copy reply" :text="text" />
            <button v-if="text" type="button" class="link" @click="save">{{ validJson ? 'Save JSON' : 'Save text' }}</button>
            <TextActions :text="text" />
            <button type="button" class="link" :disabled="!!job.operation" @click="update(job)">Refresh job</button>
            <button v-if="!running(data) || job.error" type="button" class="link" :disabled="!!job.operation || !!working" @click="forget(job)">Forget from tab</button>
            <button v-if="!running(data)" type="button" class="link" :disabled="!!job.operation || !!working" @click="remove(job)">Delete from server</button>
          </div>
        </article>
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack { overflow-wrap: anywhere; }
.attachments { border: 0; min-width: 0; margin: 0; padding: 0; }
.block { min-width: 0; grid-template-columns: minmax(0, 1fr); }
.field { min-width: 0; }
textarea { resize: vertical; }
summary { font-size: .9rem; cursor: pointer; color: var(--verdigris-deep); }
details { margin-top: .45rem; }
.row-actions.wrap { align-items: center; gap: .45rem 1rem; }
.lookup { display: grid; gap: .6rem; grid-template-columns: minmax(0, 1fr) auto; padding-top: 1rem; border-top: 1px solid var(--line); }
.lookup button { margin: 0; }
article, .continuing { padding: .85rem; border-radius: .6rem; background: var(--surface); border: 1px solid var(--line); }
article p { margin: 0; white-space: pre-wrap; }
article code { font-size: .9rem; }
</style>
