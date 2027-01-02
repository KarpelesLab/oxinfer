<script setup>
import CallbackStatus from './CallbackStatus.vue';
import { computed, inject, nextTick, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { fmtBytes, store } from '../lib/native.js';
import { callbackLabel, currentJob, running } from '../lib/jobs.js';
import { expired, linkExpired } from '../lib/files.js';
import { mediaJobId } from '../lib/backgroundJobs.js';
import { labels, jobLabel, mediaOutputs, textJobs } from '../lib/mediaJobs.js';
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
const listing = ref(false);
const recent = shallowRef([]);
const more = ref(false);
const recentError = ref('');
let controller;
onBeforeUnmount(() => controller?.abort());

async function list() {
  controller?.abort();
  controller = new AbortController();
  const { signal } = controller;
  listing.value = true;
  recentError.value = '';
  const query = new URLSearchParams({ limit: 64 });
  if (endpoint.value) query.set('endpoint', endpoint.value);
  if (status.value) query.set('status', status.value);
  try {
    const page = await store.api.get('v1/jobs?' + query, { signal });
    if (signal.aborted) return;
    recent.value = page.data.filter(item => mediaJobId(item.id)).map(item => currentJob(null, item));
    more.value = page.has_more;
  } catch (e) {
    if (!signal.aborted) recentError.value = e.message;
  } finally {
    if (!signal.aborted) listing.value = false;
  }
}
function jobName(item) {
  const time = item.created_at && new Date(1000 * item.created_at).toLocaleTimeString();
  return [time, item.cancel_requested ? 'Cancelling' : statuses[item.status], jobLabel(item), callbackLabel(item), item.id.slice(-8)].filter(Boolean).join(' · ');
}
watch([endpoint, status], list);

const opening = ref(false);
const error = ref('');
const outputs = shallowRef([]);
const results = ref(null);
const record = ref(null);
const stats = computed(() => data.value?.endpoint === '/v1/videos/depth' && data.value.result?.per_frame ? data.value.result : null);
const cancelling = computed(() => running(data.value) && (job.value.cancelling || job.value.operation === 'cancel'));

watch(() => data.value?.result, () => {
  outputs.value = data.value?.status === 'completed' ? mediaOutputs(data.value, store.api.files) : [];
}, { immediate: true });
watch(selected, () => {
  // A completed job may have been waiting in another view for some time.
  const files = outputs.value.map(o => o.file).filter(Boolean);
  if (data.value?.result?.file_id) files.push(data.value.result);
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
      <p class="hint">Use <strong>Run in background</strong> in Depth, Segment, Image, OCR, Transcribe, Speak or Isolate. Reopen a job here with its ID, the same server and the same API key. Save outputs before the temporary files expire.</p>
      <details class="more" @toggle="$event.target.open && list()">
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
        </div>
        <button type="button" class="link" :disabled="listing" @click="list">{{ listing ? 'Checking…' : 'Refresh list' }}</button>
        <p v-if="recentError" class="error" role="alert">{{ recentError }}</p>
        <template v-else-if="!listing">
          <label v-if="recent.length" class="block">Recent jobs · {{ recent.length }}{{ more ? '+' : '' }}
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
        <TextJobResult v-if="textJobs[data.endpoint] && data.result" :key="selected" :data="data.result" :ocr="data.endpoint === '/v1/ocr'" />
        <DepthResult v-if="stats" :key="selected" format="json" :data="stats" />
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
        <p v-if="outputs.length" class="hint">Use <strong>Refresh job</strong> to renew download links. Deleting a job leaves its temporary files available in Files.</p>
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
.filters label { flex: 1 1 12rem; min-width: 0; }
.lookup { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: .6rem; }
.lookup button, .hint { margin: 0; }
.field { min-width: 0; text-overflow: ellipsis; }
.block { grid-template-columns: minmax(0, 1fr); }
code { font-size: .88rem; }
li { display: grid; grid-template-columns: minmax(0, 1fr); gap: .6rem; margin: .5rem 0; padding: .6rem 0; border-bottom: 1px solid var(--line); }
img, audio, video { max-width: 100%; max-height: 36vh; }
</style>
