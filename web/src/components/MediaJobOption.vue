<script setup>
import CallbackStatus from './CallbackStatus.vue';
import MediaJobTime from './MediaJobTime.vue';
import { computed, inject, ref, watch } from 'vue';
import { callbackIssue, running, submissionError } from '../lib/jobs.js';
import { store } from '../lib/native.js';
import CopyText from './CopyText.vue';
import JobCallback from './JobCallback.vue';

const props = defineProps({ endpoint: { type: String, required: true }, model: String, disabled: Boolean, textOutput: Boolean });
const select = inject('selectPage');
const { jobs, selected, full, remember, update } = inject('mediaJobs');
const enabled = ref(false);
const callback = ref(null);
const last = ref('');
const row = computed(() => jobs.value.find(j => j.id === last.value));
const ready = computed(() => !enabled.value || (!full.value && !callbackIssue(callback.value)));
const issue = ref('');
let deliver;
watch(enabled, () => { callback.value = null; });
watch([() => props.endpoint, () => props.model], () => {
  callback.value = null;
  last.value = '';
  detach();
});

// A tool can display the latest result alongside its draft. Detach the
// receiver when the user changes inputs, keeping the job in Media jobs.
function detach() {
  deliver = null;
  issue.value = '';
}
watch(() => row.value?.data, data => {
  if (!data || running(data) || !deliver) return;
  const receive = deliver;
  detach();
  if (data.status === 'completed') {
    try { receive(data.result); }
    catch (e) { issue.value = e.message; }
  }
});

async function submit(body, signal, receive) {
  if (!enabled.value || !ready.value) throw new Error('Check the background job settings.');
  const address = callback.value?.trim();
  callback.value = null;
  const settings = { async: true, file_mode: 'reference' };
  if (address) settings.callback_url = address;
  const multipart = body instanceof FormData;
  if (multipart) for (const [key, value] of Object.entries(settings)) body.set(key, String(value));
  const input = multipart ? { body } : { json: { ...body, ...settings } };
  try {
    const response = await store.api.raw(props.endpoint, { method: 'POST', ...input, signal });
    const data = await response.json();
    signal.throwIfAborted();
    const submitted = remember(data);
    last.value = submitted.id;
    deliver = receive;
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new Error(submissionError(e, address));
  }
}
function open() {
  if (row.value) selected.value = row.value.id;
  select('jobs');
}
defineExpose({ enabled, ready, submit, detach });
</script>

<template>
  <section class="option" aria-label="Background processing">
    <label class="inline"><input type="checkbox" v-model="enabled" :disabled="disabled" /> Run in background</label>
    <template v-if="enabled">
      <p class="hint">{{ textOutput ? 'Large outputs use temporary files.' : 'Outputs use temporary files.' }} The job continues after you leave. Copy its ID to reopen it with the same server and key.</p>
      <JobCallback v-model="callback" :disabled="disabled" />
      <p v-if="full" class="hint">Forget a job in Media jobs before starting another.</p>
    </template>
    <div v-if="enabled || row" class="row-actions wrap">
      <template v-if="row">
        <strong role="status">{{ row.cancelling && running(row.data) ? 'Cancelling' : row.data.status === 'in_progress' ? row.data.stage || 'Running' : row.data.status }}</strong>
        <span v-if="running(row.data) && row.data.steps">{{ row.data.step || 0 }} of {{ row.data.steps }}</span>
        <CallbackStatus :job="row.data" />
        <MediaJobTime :job="row.data" />
        <code>{{ row.id }}</code>
        <CopyText :text="row.id" label="Copy job ID" caption="Copy ID" />
        <button v-if="running(row.data)" class="link" type="button" :disabled="row.operation === 'cancel' || row.cancelling" @click="update(row, 'cancel')">Cancel job</button>
      </template>
      <button class="link" type="button" @click="open">Open media jobs</button>
    </div>
    <p v-if="issue || row?.error || row?.data.error" role="alert" class="error">{{ issue || row.error || row.data.error.message }}</p>
  </section>
</template>

<style scoped>
.option { min-width: 0; overflow-wrap: anywhere; }
.hint, .inline { margin: 0; }
.row-actions.wrap { align-items: center; margin-top: .4rem; font-size: .92rem; }
code { font-size: .88rem; }
</style>
