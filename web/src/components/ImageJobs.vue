<script setup>
import CallbackStatus from './CallbackStatus.vue';
import MediaJobTime from './MediaJobTime.vue';
// Background image jobs run independently of the current model. Keep the
// job panel and in-flight IDs available while browsing other tools.
import { computed, ref, watch } from 'vue';
import { store } from '../lib/native.js';
import { mediaJobId, useBackgroundJobs } from '../lib/backgroundJobs.js';
import { callbackIssue, running, submissionError } from '../lib/jobs.js';
import { imageFromJob } from '../lib/image.js';
import CopyText from './CopyText.vue';
import JobCallback from './JobCallback.vue';

const props = defineProps({ enabled: Boolean, busy: Boolean, model: String, shown: String });
const emit = defineEmits(['busy', 'result']);
const { jobs, job, selected, active, full, signal, remember, resume, update, forget } = useBackgroundJobs(store.api, 'media');
const callback = ref(null);
const lookup = ref('');
const opening = ref(false);
const error = ref('');
const data = computed(() => job.value?.data);
const otherJob = computed(() => data.value?.endpoint && !['/v1/images/generations', '/v1/images/edits'].includes(data.value.endpoint));
const cancelling = computed(() => running(data.value) && (job.value.cancelling || job.value.operation === 'cancel'));
const ready = computed(() => !opening.value && !full.value && !callbackIssue(callback.value));
const statuses = { queued: 'Queued', in_progress: 'Running', completed: 'Complete', failed: 'Failed', cancelled: 'Cancelled' };
watch(active, busy => emit('busy', busy));
watch(() => jobs.value.map(row => row.data.status), () => {
  for (const row of jobs.value) if (row.data.status === 'failed' || row.data.status === 'cancelled') row.replay = null;
});
watch([() => props.model, () => props.enabled], () => { callback.value = null; });

async function submit(session, replay, source, again) {
  if (opening.value || full.value) throw new Error('Wait for the current lookup or forget a job before starting another.');
  const address = again ? '' : callback.value?.trim();
  if (!again) callback.value = null;
  try {
    const data = await session.generate(replay.request, null, null, { callback: address });
    signal.throwIfAborted();
    const row = remember(data, replay.request.prompt);
    row.started = true;
    row.source = source;
    // The results view already bounds the media it retains. Bound the
    // original uploads for pending jobs separately until the first view.
    const pending = jobs.value.reduce((bytes, j) => bytes + (j.replay?.bytes || 0), 0);
    if (pending + replay.bytes <= 8 * 1024 * 1024) row.replay = replay;
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new Error(submissionError(e, address));
  }
}
defineExpose({ ready, submit });

async function open() {
  if (props.busy || opening.value || !mediaJobId(lookup.value.trim())) return;
  opening.value = true;
  error.value = '';
  try {
    await resume(lookup.value.trim());
    lookup.value = '';
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    opening.value = false;
  }
}
function remove(row) {
  if (window.confirm('Delete the job record from the server? Its temporary files will remain available until they expire or you remove them.')) {
    update(row, 'delete');
  }
}

async function display(row) {
  if (props.busy || row.showing) return;
  const model = props.model;
  row.showing = true;
  row.displayError = '';
  try {
    const image = await imageFromJob(row.data.result, store.api.files, signal);
    if (row !== job.value || model !== props.model || props.busy || !props.enabled || signal.aborted) return;
    emit('result', {
      ...image, jobId: row.id, model: row.data.model, source: row.source, replay: row.replay,
      description: row.replay?.request.prompt || '', secs: image.elapsed,
    });
    row.replay = null;
    row.shown = true;
    row.missing = image.missing || 0;
  } catch (e) {
    if (!signal.aborted) row.displayError = e.message;
  } finally {
    row.showing = false;
  }
}
// A late result should never replace a newer job, or an image the
// user generated after turning background mode off.
watch([data, () => props.enabled, () => props.busy], ([v, enabled, busy]) => {
  if (v?.status !== 'completed' || otherJob.value || !enabled || busy) return;
  const row = job.value;
  const missing = v.result?.data?.filter(file => file.status === 'unavailable').length;
  if (row.shown && props.shown === selected.value && row.missing !== missing) display(row);
  else if (!row.shown && !row.displayError && (!row.started || v.model === props.model)) display(row);
});
</script>

<template>
  <section v-show="enabled" aria-label="Image jobs" class="jobs">
    <div class="row-actions wrap">
      <strong>Background jobs</strong>
      <span v-if="active" class="working" role="status">{{ jobs.filter(j => running(j.data)).length }} in progress</span>
    </div>
    <p class="hint">The server keeps working after you leave. Copy the job ID first and return with the same key. Outputs use temporary files and can expire.</p>
    <JobCallback v-model="callback" :disabled="busy" image />
    <form class="lookup" @submit.prevent="open">
      <input aria-label="Image job ID" class="field" v-model="lookup" placeholder="Image job ID · job_…" autocomplete="off" autocapitalize="none"
        spellcheck="false" :disabled="opening" @input="error = ''" />
      <button class="quiet" type="submit" :disabled="busy || opening || !mediaJobId(lookup.trim())">{{ opening ? 'Opening…' : 'Open by ID' }}</button>
    </form>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-if="full" class="hint">This tab holds up to 32 jobs. Forget a job to start another.</p>
    <select v-if="jobs.length > 1" class="field" v-model="selected" aria-label="Image jobs in this tab">
      <option v-for="row in jobs" :value="row.id" :key="row.id">{{ statuses[row.data.status] }} · {{ row.data.model }} · {{ row.id.slice(-8) }} {{ row.summary }}</option>
    </select>
    <div v-if="job" :key="selected" class="record">
      <div class="row-actions wrap">
        <strong role="status">{{ cancelling ? 'Cancelling' : statuses[data.status] }} · {{ data.model }}</strong>
        <CallbackStatus :job="data" />
        <MediaJobTime :job="data" />
        <template v-if="running(data)">
          <span v-if="data.steps">Step {{ data.step || 0 }} of {{ data.steps }}</span>
          <span v-else-if="data.stage">{{ data.stage }}</span>
          <button type="button" class="quiet" :disabled="cancelling" @click="update(job, 'cancel')">
            {{ cancelling ? 'Cancelling…' : 'Cancel job' }}
          </button>
        </template>
        <p v-if="otherJob" class="hint">Use Tools → Media jobs to open results for this task.</p>
        <button v-else-if="data.status === 'completed' && shown !== selected" type="button" class="quiet"
          :disabled="busy || job.showing" @click="display(job)">{{ job.showing ? 'Opening…' : 'Show result' }}</button>
      </div>
      <p v-if="job.error || job.displayError || data.error" role="alert" class="error">{{ job.error || job.displayError || data.error.message }}</p>
      <div class="row-actions wrap">
        <code>{{ job.id }}</code>
        <CopyText :text="job.id" label="Copy image job ID" caption="Copy ID" />
        <button type="button" class="link" :disabled="!!job.operation" @click="update(job)">Refresh job</button>
        <button v-if="!running(data) || job.error" type="button" class="link" :disabled="!!job.operation" @click="forget(job)">Forget from tab</button>
        <button v-if="!running(data)" type="button" class="link" :disabled="!!job.operation" @click="remove(job)">Delete job record</button>
      </div>
    </div>
  </section>
</template>

<style scoped>
.jobs, .record { display: grid; grid-template-columns: minmax(0, 1fr); gap: .5rem; overflow-wrap: anywhere; }
.jobs { max-width: 48rem; padding: .85rem; border: 1px solid var(--line); border-radius: .6rem; background: var(--surface); margin-bottom: 1rem; }
.record { padding-top: .65rem; border-top: 1px solid var(--line); }
.hint, .quiet, .error { margin: 0; }
.row-actions.wrap { gap: .35rem 1rem; align-items: center; }
.lookup { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: .6rem; }
.field { min-width: 0; text-overflow: ellipsis; }
code { font-size: .9rem; }
</style>
