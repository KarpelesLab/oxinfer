<script setup>
import CallbackStatus from './CallbackStatus.vue';
import MediaJobTime from './MediaJobTime.vue';
import { computed, inject, nextTick, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { allModels, fmtBytes, store } from '../lib/native.js';
import { callbackLabel, currentJob, running } from '../lib/jobs.js';
import { expired, linkExpired } from '../lib/files.js';
import { mediaJobId } from '../lib/backgroundJobs.js';
import { labels, jobLabel, mediaOutputs, textJobs } from '../lib/mediaJobs.js';
import { readRegions, regionsPath } from '../lib/speechRegions.js';
import SpeechRegions from './SpeechRegions.vue';
import TextJobResult from './TextJobResult.vue';
import CopyText from './CopyText.vue';
import OpenWith from './OpenWith.vue';
import SegmentBoxes from './SegmentBoxes.vue';
import DepthResult from './DepthResult.vue';

const { jobs, selected, job, resume, update, forget } = inject('mediaJobs');
const data = computed(() => job.value?.data);
const statuses = { queued: 'Queued', in_progress: 'Running', completed: 'Complete', failed: 'Failed', cancelled: 'Cancelled' };
const lookup = ref('');
const endpoint = ref('');
const status = ref('');
const notification = ref('');
const model = ref('');
const listing = ref(false);
const recent = shallowRef([]);
const cursors = shallowRef([]);
const next = ref('');
const recentError = ref('');
const notice = ref('');
const modelNames = computed(() => [...new Set([
  ...allModels().map(m => m.id), ...jobs.value.map(row => row.data.model), ...recent.value.map(j => j.model),
].filter(Boolean))].sort());
const filtered = computed(() => endpoint.value || status.value || notification.value || model.value);
let controller;
let debounce;
function stopListing() {
  clearTimeout(debounce);
  controller?.abort();
  listing.value = false;
}
onBeforeUnmount(stopListing);

async function list(path = [], restarted = false) {
  stopListing();
  controller = new AbortController();
  const { signal } = controller;
  listing.value = true;
  recentError.value = notice.value = next.value = '';
  recent.value = [];
  const query = new URLSearchParams({ limit: 16 });
  if (endpoint.value) query.set('endpoint', endpoint.value);
  if (status.value) query.set('status', status.value);
  if (notification.value) query.set('callback_status', notification.value);
  if (model.value) query.set('model', model.value);
  if (path.length) query.set('after', path.at(-1));
  try {
    const page = await store.api.get('v1/jobs?' + query, { signal });
    if (signal.aborted) return;
    const last = page.last_id || page.data.at(-1)?.id;
    if (page.has_more && (!mediaJobId(last) || path.includes(last))) throw new Error('The server returned an invalid page of jobs.');
    recent.value = page.data.filter(item => mediaJobId(item.id)).map(item => currentJob(null, item));
    cursors.value = path;
    next.value = page.has_more ? last : '';
    if (restarted) notice.value = 'That page expired. Showing the newest matches.';
  } catch (e) {
    if (signal.aborted) return;
    if (path.length && e.status === 404) return list([], true);
    recentError.value = e.message;
  } finally {
    if (!signal.aborted) listing.value = false;
  }
}
function resetFilters() {
  endpoint.value = status.value = notification.value = model.value = '';
}
function jobName(item) {
  const time = item.created_at && new Date(1000 * item.created_at).toLocaleTimeString();
  return [time, item.cancel_requested ? 'Cancelling' : statuses[item.status], jobLabel(item), callbackLabel(item), item.id.slice(-8)].filter(Boolean).join(' · ');
}
watch([endpoint, status, notification, model], ([, , , value], [, , , old]) => {
  if (!value || value === old) return list();
  // Avoid a request for each character of a model ID.
  stopListing();
  listing.value = true;
  debounce = setTimeout(list, 300);
});

const opening = ref(false);
const error = ref('');
const outputs = shallowRef([]);
const speech = shallowRef(null);
const speechError = ref('');
const results = ref(null);
const record = ref(null);
const stats = computed(() => data.value?.endpoint === '/v1/videos/depth' && data.value.result?.per_frame ? data.value.result : null);
const cancelling = computed(() => running(data.value) && (job.value.cancelling || job.value.operation === 'cancel'));

watch(() => data.value?.result, () => {
  outputs.value = data.value?.status === 'completed' ? mediaOutputs(data.value, store.api.files) : [];
  speech.value = null;
  speechError.value = '';
  if (data.value?.endpoint === '/' + regionsPath && data.value.status === 'completed') {
    try {
      speech.value = readRegions(data.value.result, store.api.files);
    } catch (e) {
      speechError.value = e.message;
    }
  }
}, { immediate: true });
watch(selected, () => {
  // A completed job may have been waiting in another view for some time.
  const files = outputs.value.map(o => o.file).filter(Boolean);
  if (data.value?.result?.file_id) files.push(data.value.result);
  if (speech.value) {
    const result = data.value.result;
    files.push(...result.segments.filter(s => s.file_id));
    if (result.probabilities_file) files.push(result.probabilities_file);
  }
  if (files.some(file => expired(file) || linkExpired(file)) && !job.value.operation) update(job.value);
}, { immediate: true });

async function open() {
  if (opening.value || !mediaJobId(lookup.value.trim())) return;
  opening.value = true;
  error.value = '';
  try {
    await resume(lookup.value.trim());
    lookup.value = '';
    await nextTick();
    record.value?.scrollIntoView({ block: 'nearest' });
  } catch (e) {
    error.value = e.message;
  } finally {
    opening.value = false;
  }
}
async function remove(row) {
  if (window.confirm('Delete this job record? The output files remain available until they expire or you delete them in Files.')) {
    await update(row, 'delete');
    if (!row.error) recent.value = recent.value.filter(item => item.id !== row.id);
  }
}
function pauseOthers(event) {
  for (const item of results.value.querySelectorAll('audio, video')) if (item !== event.target) item.pause();
}
</script>

<template>
  <main class="pane" aria-label="Media jobs">
    <div class="stack">
      <h2>Media jobs</h2>
      <p class="hint">Use <strong>Run in background</strong> in Depth, Segment, Image, OCR, Transcribe, Speak, Isolate, Separate or Speech regions. Reopen a job here with its ID, the same server and the same API key. Save outputs before the temporary files expire.</p>
      <details class="more" @toggle="$event.target.open ? list() : stopListing()">
        <summary>Find recent jobs on this server</summary>
        <p class="hint">Clients sharing a key see the same list. Finished jobs expire after 30 minutes, when the list fills or on restart.</p>
        <div class="filters">
          <label class="block">Task
            <select class="field" v-model="endpoint" aria-label="Task">
              <option value="">All tasks</option>
              <option v-for="(name, path) in labels" :key="path" :value="path">{{ name }}</option>
            </select>
          </label>
          <label class="block">Status
            <select class="field" v-model="status" aria-label="Status">
              <option value="">All statuses</option>
              <option v-for="(name, key) in statuses" :key="key" :value="key">{{ name }}</option>
            </select>
          </label>
          <label class="block">Notification
            <select class="field" v-model="notification" aria-label="Notification">
              <option value="">All jobs</option>
              <option value="pending">Pending</option>
              <option value="delivered">Delivered</option>
              <option value="failed">Failed</option>
            </select>
          </label>
          <label class="block">Model ID
            <input class="field" type="search" aria-label="Model ID" v-model.trim="model" list="job-models" autocomplete="off" autocapitalize="none"
              spellcheck="false" placeholder="Exact ID, case-sensitive" @keydown.enter.prevent="list()" />
            <datalist id="job-models"><option v-for="name in modelNames" :key="name" :value="name"></option></datalist>
          </label>
        </div>
        <div class="row-actions wrap">
          <button type="button" class="link" :disabled="listing" @click="list()">{{ listing ? 'Checking…' : 'Refresh list' }}</button>
          <button v-if="filtered" type="button" class="link" @click="resetFilters">Clear filters</button>
          <span v-if="!listing && !recentError && (next || cursors.length)" class="row-actions wrap">
            <button type="button" class="link" :disabled="!cursors.length" @click="list(cursors.slice(0, -1))">Newer jobs</button>
            <span class="hint">Page {{ cursors.length + 1 }}</span>
            <button type="button" class="link" :disabled="!next" @click="list([...cursors, next])">Older jobs</button>
          </span>
        </div>
        <p v-if="notice" role="status" class="hint">{{ notice }}</p>
        <p v-if="recentError" class="error" role="alert">{{ recentError }}</p>
        <template v-else-if="!listing">
          <label v-if="recent.length" class="block">Recent jobs · {{ recent.length }}{{ next ? '+' : '' }}
            <select class="field" aria-label="Recent jobs" :value="''" :disabled="opening"
              @change="lookup = $event.target.value; $event.target.value = ''; open()">
              <option disabled value="">Open a job…</option>
              <option v-for="item in recent" :key="item.id" :value="item.id">{{ jobName(item) }}</option>
            </select>
          </label>
          <p v-else class="hint">No matching jobs.</p>
        </template>
      </details>
      <form class="lookup" @submit.prevent="open">
        <input aria-label="Media job ID" class="field" v-model="lookup" autocomplete="off" autocapitalize="none" spellcheck="false"
          placeholder="Job ID · job_…" :disabled="opening" @input="error = ''" />
        <button class="quiet" type="submit" :disabled="opening || !mediaJobId(lookup.trim())">{{ opening ? 'Opening…' : 'Open by ID' }}</button>
      </form>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <p v-if="!jobs.length" class="hint">No jobs in this list yet. This tab tracks up to 32 jobs until reload. Image keeps its own list and accepts the same image job IDs.</p>
      <template v-if="job">
        <label v-if="jobs.length > 1" class="block">Jobs in this tab
          <select class="field" v-model="selected" aria-label="Jobs in this tab">
            <option v-for="row in jobs" :key="row.id" :value="row.id">{{ jobName(row.data) }}</option>
          </select>
        </label>
        <section :key="selected" class="stack record" ref="record">
          <h2>{{ jobLabel(data) }}</h2>
          <div class="row-actions wrap">
            <strong role="status">{{ cancelling ? 'Cancelling' : statuses[data.status] }}</strong>
            <CallbackStatus :job="data" />
            <MediaJobTime :job="data" full />
            <template v-if="running(data)">
              <span v-if="data.stage">{{ data.stage }}</span>
              <span v-if="data.steps">{{ data.step || 0 }} of {{ data.steps }}</span>
              <button type="button" class="quiet" :disabled="cancelling" @click="update(job, 'cancel')">Cancel job</button>
            </template>
            <code>{{ job.id }}</code>
            <CopyText :text="job.id" label="Copy job ID" caption="Copy ID" />
          </div>
          <p v-if="job.error || data.error" role="alert" class="error">{{ job.error || data.error.message }}</p>
          <div class="row-actions wrap">
            <button type="button" class="link" :disabled="!!job.operation" @click="update(job)">Refresh job</button>
            <button v-if="!running(data) || job.error" type="button" class="link" :disabled="!!job.operation" @click="forget(job)">Forget from tab</button>
            <button v-if="!running(data)" type="button" class="link" :disabled="!!job.operation" @click="remove(job)">Delete job record</button>
          </div>
        </section>
        <TextJobResult v-if="textJobs[data.endpoint] && data.result" :key="selected" :data="data.result" :ocr="data.endpoint === '/v1/ocr'"
          :languages="data.endpoint === '/v1/audio/languages'" :answer="data.endpoint === '/v1/audio/answers'" />
        <DepthResult v-if="stats" :key="selected" format="json" :data="stats" />
        <SpeechRegions v-if="speech" :key="selected" :data="speech" />
        <p v-if="speechError" role="alert" class="error">{{ speechError }}</p>
        <p v-if="data.result?.instances?.length === 0" class="hint">No objects found.</p>
        <div v-else-if="data.result?.instances?.length" class="row-actions wrap">
          <span>Objects found · {{ data.result.instances.length }}</span>
          <SegmentBoxes :result="data.result" />
        </div>
        <ul v-if="outputs.length" ref="results" class="plain">
          <li v-for="item in outputs" :key="item.name">
            <p v-if="item.error" class="error">{{ item.name }} · {{ item.error }}</p>
            <template v-else>
              <img v-if="item.file.type === 'image/png'" :src="item.file.download_url" :alt="item.name" loading="lazy" />
              <video v-if="item.file.type === 'video/mp4'" :src="item.file.download_url" controls playsinline preload="metadata" @play="pauseOthers" />
              <audio v-if="item.file.type === 'audio/wav'" :src="item.file.download_url" controls preload="none" @play="pauseOthers" />
              <div class="row-actions wrap">
                <a class="link" :href="item.file.download_url" :download="item.name" referrerpolicy="no-referrer">Download {{ item.name }}</a>
                <span v-if="item.file.size">{{ fmtBytes(item.file.size) }}</span>
                <span v-if="item.note">{{ item.note }}</span>
                <CopyText :text="item.file.file_id" :label="'Copy file ID for ' + item.name" caption="Copy file ID" />
                <OpenWith v-if="/^(audio|image|video)\//.test(item.file.type)" :file="item.file" :name="item.name" />
              </div>
            </template>
          </li>
        </ul>
        <p v-if="outputs.length || speech" class="hint">Use <strong>Refresh job</strong> to renew download links. Deleting a job leaves its temporary files available in Files.</p>
      </template>
    </div>
  </main>
</template>

<style scoped>
.pane { flex: 1; overflow-wrap: anywhere; }
.stack { margin: 0 auto; width: 100%; grid-template-columns: minmax(0, 1fr); }
.record { padding: .9rem; background: var(--surface); border: 1px solid var(--line); border-radius: .65rem; }
.row-actions.wrap { gap: .4rem 1rem; align-items: center; }
.filters { display: flex; gap: .45rem .8rem; flex-wrap: wrap; margin-bottom: .5rem; }
.filters label { flex: 1 1 14rem; min-width: 0; }
.lookup { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: .6rem; }
.lookup button, .hint { margin: 0; }
.field { min-width: 0; text-overflow: ellipsis; }
.block { grid-template-columns: minmax(0, 1fr); }
code { font-size: .88rem; }
li { display: grid; grid-template-columns: minmax(0, 1fr); gap: .6rem; margin: .5rem 0; padding: .6rem 0; border-bottom: 1px solid var(--line); }
img, audio, video { max-width: 100%; max-height: 36vh; }
</style>
