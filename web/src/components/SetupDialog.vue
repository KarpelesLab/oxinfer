<script setup>
// The guided setup of one model: what it needs (the files, their size, the free disk space), the
// download with live progress (server-sent events; a download keeps running when the page is
// closed, and opening this again reattaches to it), then the load, and a way to use it. In a
// cluster it also says which members have the files, proposes the member to download to or to
// load on (with why), and lets another be picked; the download and the load then run there.
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue';
import { cacheJobFraction, cacheJobRunning, verificationLine, store, refresh, fmtBytes, fmtSecs, loadLine, loadModel, clusterModel } from '../lib/native.js';

import ChatLoadSettings from './ChatLoadSettings.vue';
import AdapterSettings from './AdapterSettings.vue';
import { newAdapters, supportsAdapters } from '../lib/adapters.js';
import { buildLoadOptions } from '../lib/loadOptions.js';

const props = defineProps({
  spec: { type: String, required: true },
  model: { type: Object, default: null }, // its catalog entry, when it has one
  precision: { type: String, default: '' },
});
const emit = defineEmits(['close', 'use', 'variant']);

const dlg = ref(null);
const plan = ref(null);
const planError = ref('');
const planning = ref(false);
const job = ref(null);
const jobError = ref('');
const variant = ref(0);
const quant = ref('');
const alias = ref('');
const extra = ref('');
const loadError = ref('');
const loadedId = ref('');
let watching = null;
// In a cluster: where a load and a download would go (POST /v1/cluster/models/place), the
// member picked instead of the first (a node id), and the members the download and the load
// went to (null: this one).
const place = ref(null);
const member = ref('');
const jobMember = ref(null);
const loadMember = ref(null);
let loadAsked = 0;

const isPath = computed(() => /^(\/|~|\.|[A-Za-z]:\\)/.test(props.spec));
// These are separate checkpoint files. The precision choices below
// control how one selected file loads into memory.
const ggufs = ref(null);
const listing = ref(false);
const listingError = ref('');
const ggufSearch = ref('');
const picking = computed(() => !plan.value && ggufs.value?.length);
const ggufRepo = computed(() => picking.value || (!isPath.value && /^[^/:]+\/[^/:]+:.+/.test(props.spec)));
const choices = computed(() => {
  const q = ggufSearch.value.trim().toLowerCase();
  return (ggufs.value || []).filter((m) => !q || m.file.toLowerCase().includes(q));
});
async function compareFiles() {
  listing.value = true;
  listingError.value = '';
  try {
    ggufs.value = (await store.api.ggufVariants(props.spec)).models;
  } catch (e) {
    listingError.value = e.message;
  } finally {
    listing.value = false;
  }
}

const variants = computed(() => props.model?.variants || []);
// Start with the precision chosen in Compare, otherwise the recommendation.
const chosen = computed(() => variants.value[variant.value]);
const isolator = props.model?.kind === 'isolation' || props.model?.capabilities?.includes('voice-isolation') ||
  props.spec.toLowerCase() === 'inworld/voice-isolator';
const allowAdapters = !isolator && supportsAdapters(props.model);
const adapters = ref(newAdapters(allowAdapters ? props.model?.kind || '' : ''));
const guessChat = computed(() => !isolator && (props.model ? props.model.kind === 'chat' : adapters.value.target !== 'image'));
const tuning = ref({});
const parsed = computed(() => {
  const selected = /--quant (\S+)/.exec(chosen.value?.args || '')?.[1] || (!props.model && guessChat.value && quant.value);
  return buildLoadOptions(selected, guessChat.value || isolator ? tuning.value : {}, extra.value,
    { ...adapters.value, explicitKind: !props.model });
});
const options = computed(() => parsed.value.options);
const locating = ref(false);
const submitting = ref(false);
let placement, delay;
const downloading = computed(() => cacheJobRunning(job.value));
const verifying = computed(() => job.value?.operation === 'verify');
const downloaded = computed(() => !verifying.value && job.value?.status === 'done');
const fileStates = {
  matches: 'Checksum matches the listing',
  changed: 'Checksum differs from the listing',
  recorded: 'Verified earlier',
  unverified: 'Unchecked',
  partial: 'Partial download',
  reusable: 'Can link from cache',
  wrong_size: 'Wrong size',
  missing: 'Missing',
};
const clustered = computed(() => !!store.cluster);
// The members that have the files, and those to choose from: where it can be loaded when the
// files are somewhere, else where it can be downloaded to. Best first.
const have = computed(() => place.value?.download.have || []);
const places = computed(() => (!place.value ? [] : isPath.value || have.value.length ? place.value.load : place.value.download.places));
const target = computed(() => places.value.find((p) => p.id === member.value) || places.value[0] || null);
const remote = computed(() => clustered.value && target.value && !target.value.self);
const targetHas = computed(() => !!target.value && (isPath.value ? target.value.how !== 'download' : have.value.some((h) => h.id === target.value.id)));
const canCheck = computed(() => !remote.value && store.status?.admin && !plan.value?.local && plan.value?.files?.some((f) =>
  ['changed', 'recorded', 'unverified', 'matches', 'wrong_size'].includes(f.cache)));
const changed = computed(() => !remote.value && (plan.value?.changed_files > 0 || (verifying.value && job.value?.verification?.wrong > 0)));
const checkWarning = computed(() => changed.value || (!remote.value && verifying.value && (job.value?.verification?.no_hash || job.value?.verification?.missing || job.value?.status === 'error')));
const unknown = computed(() => plan.value?.files.some((f) => f.size == null && !f.have));
const needsDownload = computed(() => {
  if (isPath.value || !plan.value) return false;
  if (!remote.value) return (plan.value.missing > 0 || unknown.value) && !downloaded.value;
  return !targetHas.value && !downloaded.value;
});
const entry = computed(() => {
  if (!loadMember.value) return (store.status?.models || []).find((m) => m.id === loadedId.value);
  // Loaded on another member: what that member says of it (a moment after it was asked).
  const c = clusterModel(loadedId.value);
  const at = c?.members.find((m) => m.id === loadMember.value.id);
  const fresh = Date.now() - loadAsked < 5000;
  if (!at || !at.listed || (at.state === 'unloaded' && fresh)) return { id: loadedId.value, state: fresh ? 'queued' : 'unloaded', load: null, kind: c?.kind };
  return { id: c.id, kind: c.kind, state: at.state, load: at.load, loaded: at.loaded };
});
const blocked = computed(() => {
  if (!plan.value) return true;
  if (remote.value) return target.value.disk_ok === false || target.value.fits === false;
  return plan.value.free !== null && !plan.value.fits;
});

function memberName(p) {
  return p.self ? 'This computer' : p.name;
}
const loadMoving = computed(() => ['queued', 'waiting', 'downloading', 'loading'].includes(entry.value?.state));
const fraction = computed(() => cacheJobFraction(job.value));

async function check() {
  planError.value = '';
  if (isPath.value) {
    plan.value = { local: true, missing: 0, total: 0, files: [] };
    locate();
    return;
  }
  planning.value = true;
  try {
    const result = await store.api.plan(props.spec);
    plan.value = result.ggufs ? null : result;
    ggufs.value = result.ggufs || null;
    ggufSearch.value = '';
    listingError.value = '';
  } catch (e) {
    planError.value = e.message;
  }
  planning.value = false;
  if (!picking.value) locate();
}

// In a cluster: where the model is and where it would go.
function cancelPlacement() {
  clearTimeout(delay);
  placement?.abort();
  locating.value = false;
}
function schedulePlacement() {
  cancelPlacement();
  if (!store.cluster || picking.value || planning.value || parsed.value.error) return;
  locating.value = true;
  delay = setTimeout(locate, 250);
}

async function locate() {
  cancelPlacement();
  if (!store.cluster || parsed.value.error) return;
  placement = new AbortController();
  const { signal } = placement;
  locating.value = true;
  try {
    const next = await store.api.clusterPlace(props.spec, { id: alias.value.trim() || undefined, options: options.value, total: plan.value?.total || undefined, signal });
    if (!signal.aborted) place.value = next;
  } catch {
    if (!signal.aborted) place.value = null;
  } finally {
    if (!signal.aborted) locating.value = false;
  }
}

async function follow(id) {
  watching?.abort();
  watching = new AbortController();
  try {
    await store.api.watchDownload(id, (j) => (job.value = j), watching.signal);
  } catch (e) {
    if (e.name !== 'AbortError') jobError.value = e.message;
  }
  if (job.value?.status === 'done') {
    await check();
    refresh();
  }
}

async function verify() {
  jobError.value = '';
  try {
    job.value = await store.api.verifyCache(props.spec);
    jobMember.value = null;
    refresh();
    follow(job.value.id);
  } catch (e) {
    jobError.value = e.message;
  }
}

async function download() {
  jobError.value = '';
  try {
    if (clustered.value && target.value) {
      const r = await store.api.clusterDownload(props.spec, { member: target.value.id, total: plan.value?.total || undefined });
      job.value = r.job;
      jobMember.value = r.member.self ? null : r.member;
    } else {
      job.value = await store.api.download(props.spec);
      jobMember.value = null;
    }
    refresh();
    // (Another member's download is followed in the cluster's list, below.)
    if (!jobMember.value) follow(job.value.id);
  } catch (e) {
    jobError.value = e.message;
  }
}

async function cancel() {
  if (!job.value) return;
  try {
    job.value = jobMember.value ? await store.api.clusterCancelDownload(jobMember.value.id, job.value.id) : await store.api.cancelDownload(job.value.id);
  } catch (e) {
    jobError.value = e.message;
  }
}

async function load() {
  if (submitting.value || locating.value || parsed.value.error) return;
  submitting.value = true;
  loadError.value = '';
  try {
    // (The member shown is the one asked for, whether it was picked or proposed.)
    const r = await loadModel(props.spec, { id: alias.value.trim() || undefined, options: options.value, member: clustered.value && target.value ? target.value.id : undefined, proposed: !member.value });
    loadAsked = Date.now();
    loadMember.value = r.member && !r.member.self ? r.member : null;
    loadedId.value = r.id;
    await refresh();
  } catch (e) {
    loadError.value = e.message;
  } finally {
    submitting.value = false;
  }
}

function close() {
  dlg.value?.close();
}

watch(
  () => entry.value?.state,
  (s) => {
    if (s === 'error') loadError.value = entry.value.load?.error || 'the load failed';
  },
);

// A download on another member: its progress comes with the cluster's list.
watch(
  () => store.cluster?.downloads,
  (list) => {
    if (!jobMember.value || !job.value) return;
    const j = (list || []).find((d) => d.member.id === jobMember.value.id && d.id === job.value.id);
    if (!j) return;
    const was = job.value.status;
    job.value = j;
    if (j.status === 'done' && was !== 'done') check();
  },
);
watch([parsed, alias], schedulePlacement);

onMounted(async () => {
  const rec = variants.value.findIndex((v) => v.recommended);
  const selected = variants.value.findIndex(v => v.label === props.precision);
  variant.value = selected >= 0 ? selected : Math.max(0, rec);
  await nextTick();
  dlg.value?.showModal();
  // A download of this model already running (the page was reloaded): follow it.
  const running = (store.status?.downloads || []).find((d) => d.model === props.spec && cacheJobRunning(d));
  const elsewhere = (store.cluster?.downloads || []).find((d) => !d.member.self && d.operation !== 'verify' && d.model === props.spec && cacheJobRunning(d));
  if (running) {
    job.value = running;
    follow(running.id);
  } else if (elsewhere) {
    job.value = elsewhere;
    jobMember.value = elsewhere.member;
    member.value = elsewhere.member.id;
  }
  check();
});
onUnmounted(() => { watching?.abort(); cancelPlacement(); });
</script>

<template>
  <dialog ref="dlg" class="setup" aria-labelledby="setup-h" @close="emit('close')">
    <div class="setup-head">
      <h2 id="setup-h" class="mono">{{ spec }}</h2>
      <button type="button" class="link" aria-label="Close" @click="close">Close</button>
    </div>
    <p v-if="model?.note" class="hint">{{ model.note }}</p>

    <ol class="steps">
      <li :class="{ done: plan && !needsDownload && !changed, warning: changed }">
        <h3>What it needs</h3>
        <p v-if="planning" role="status">Listing its files…</p>
        <p v-else-if="planError" class="error" role="alert">{{ planError }}</p>
        <template v-else-if="plan">
          <p v-if="plan.local">A file or folder on this computer: nothing to download.</p>
          <template v-else>
            <p>
              {{ plan.files.length }} file{{ plan.files.length === 1 ? '' : 's' }}, {{ fmtBytes(plan.total) }}.
              <template v-if="remote">{{ targetHas || downloaded ? `All on ${target.name}.` : `To download to ${target.name}.` }}</template>
              <template v-else-if="unknown">Some download sizes are unknown.</template>
              <template v-else-if="plan.missing === 0 && !changed">No download needed.</template>
              <template v-else-if="plan.missing === 0">Files cached.</template>
              <template v-else-if="plan.missing < plan.total">{{ fmtBytes(plan.missing) }} still to download.</template>
              <template v-else>{{ fmtBytes(plan.missing) }} to download.</template>
            </p>
            <p v-if="!remote && changed" class="error" role="alert" data-testid="changed-weights">
              Cached files differ from the hub listing. Checking leaves them in place. Review the differences before loading.
            </p>
            <details v-if="!remote && plan.files.some((f) => f.cache)" class="files">
              <summary>Cached files and checksums</summary>
              <ul class="plain">
                <li v-for="f in plan.files" :key="f.name">
                  <span class="mono">{{ f.name }}</span>
                  <span :class="{ error: f.cache === 'changed' || f.cache === 'wrong_size' }">{{ fileStates[f.cache] || f.cache }}</span>
                </li>
              </ul>
            </details>
            <p v-if="have.length" class="hint" data-testid="have">In the cluster already: {{ have.map((h) => `${h.self ? 'this computer' : h.name} (${fmtBytes(h.bytes)})`).join(', ') }}.</p>
            <p v-if="plan.free !== null && plan.missing > 0 && !remote" :class="plan.fits ? 'hint' : 'error'">
              {{ fmtBytes(plan.free) }} free on the disk{{ plan.fits ? '.' : ': not enough room. Delete downloaded models in the list below first.' }}
            </p>
            <p v-if="chosen" class="hint">Selected {{ chosen.label }}<template v-if="chosen.memory_gb != null"> · {{ chosen.memory_gb.toFixed(1) }} GB of memory</template>. Some pipelines fetch a few more parts when they load.</p>
            <p v-if="chosen?.accelerator" class="accel"><strong>Runs on:</strong> {{ chosen.accelerator }}</p>
          </template>
        </template>
        <div v-if="ggufRepo && !planning && !entry && !downloading" class="ggufs">
          <button v-if="!ggufs" type="button" class="link" :disabled="listing" @click="compareFiles">{{ listing ? 'Listing files…' : 'Compare GGUF files' }}</button>
          <p v-if="listingError" class="error" role="alert">{{ listingError }}</p>
          <template v-if="ggufs?.length">
            <h4>Choose a GGUF file</h4>
            <p class="hint">Sizes include split parts. Projectors and draft models can add to the download. Files marked “Repository only” may need a loader oxinfer doesn’t support.</p>
            <input v-if="ggufs.length > 6" v-model="ggufSearch" class="field" type="search" aria-label="Filter GGUF files" placeholder="Filter by quant or filename" />
            <ul class="plain" data-testid="gguf-files">
              <li v-for="row in choices" :key="row.model">
                <button
                  type="button" :aria-current="row.model === spec ? 'true' : undefined"
                  :disabled="row.model === spec" :title="row.file" @click="emit('variant', row.model)"
                >
                  <span class="mono">{{ row.quant }}</span>
                  <span>{{ row.bytes === null ? 'Unknown size' : fmtBytes(row.bytes) }}</span>
                  <span class="hint">
                    {{ row.curated ? 'Catalog' : 'Repository only' }}
                    <template v-if="row.parts > 1"> · {{ row.parts }} parts</template>
                    <template v-if="row.changed_files"> · Checksum changed</template>
                    <template v-else-if="row.cached"> · Cached here</template>
                    <template v-else-if="row.missing === 0"> · Can link locally</template>
                    <template v-else-if="row.missing !== null && row.missing < row.bytes"> · {{ fmtBytes(row.missing) }} to fetch</template>
                  </span>
                </button>
              </li>
            </ul>
            <p v-if="!choices.length" class="hint">No matching files.</p>
          </template>
          <p v-else-if="ggufs" class="hint">No complete GGUF selections found.</p>
        </div>
      </li>

      <li v-if="clustered && places.length" class="done">
        <h3>Where</h3>
        <label class="block">
          <span class="sr-only">Member of the cluster</span>
          <select v-model="member" class="field" data-testid="member" :disabled="downloading || !!entry">
            <option value="">{{ memberName(places[0]) }} (best)</option>
            <option v-for="p in places.slice(1)" :key="p.id" :value="p.id">{{ memberName(p) }}</option>
          </select>
        </label>
        <p v-if="target" class="hint">{{ memberName(target) }}: {{ target.why }}.</p>
      </li>

      <li v-if="!isPath && !picking" :class="{ done: plan && !needsDownload && !downloading && !checkWarning, warning: checkWarning }">
        <h3>Download and verify</h3>
        <template v-if="verifying && !remote">
          <div v-if="downloading" class="bar"><div class="fill" :style="{ width: `${(fraction * 100).toFixed(1)}%` }"></div></div>
          <p role="status" data-testid="verification" :class="{ error: job.status === 'error' || job.verification?.wrong }">{{ verificationLine(job) }}</p>
          <p v-if="downloading && job.file" class="hint mono">{{ job.file }}</p>
          <details v-if="job.verification?.problems?.length" class="problems">
            <summary>Review file checks</summary>
            <ul class="plain">
              <li v-for="f in job.verification.problems" :key="f.name" class="hint"><span class="mono">{{ f.name }}</span> · {{ f.note }}</li>
            </ul>
            <p class="hint" v-if="job.verification.problems.length < job.verification.missing + job.verification.no_hash + job.verification.wrong">Showing the first eight files with issues.</p>
          </details>
        </template>
        <template v-else-if="job && !verifying">
          <div class="bar"><div class="fill" :style="{ width: `${(fraction * 100).toFixed(1)}%` }"></div></div>
          <p role="status">
            <template v-if="job.status === 'planning'">Listing the files…</template>
            <template v-else-if="job.status === 'downloading'">
              {{ fmtBytes(job.done) }}{{ job.total ? ` of ${fmtBytes(job.total)}` : '' }}
              <template v-if="job.speed"> · {{ fmtBytes(job.speed) }}/s</template>
              <template v-if="job.eta"> · {{ fmtSecs(job.eta) }} left</template>
            </template>
            <template v-else-if="job.status === 'done'">Downloaded{{ job.downloaded ? ` ${fmtBytes(job.downloaded)}` : '' }} in {{ fmtSecs(job.elapsed) }}.</template>
            <template v-else-if="job.status === 'cancelled'">Cancelled. The part downloaded is kept: downloading again resumes it.</template>
            <template v-else-if="job.status === 'error'"><span class="error">Failed: {{ job.error }}</span></template>
          </p>
          <details v-if="job.files?.length" class="files">
            <summary>Files ({{ job.files.length }})</summary>
            <ul class="plain">
              <li v-for="f in job.files" :key="f.name">
                <span class="mono">{{ f.name }}</span>
                <span class="num">{{ f.total ? `${Math.floor((100 * f.done) / f.total)}% of ${fmtBytes(f.total)}` : fmtBytes(f.done) }}</span>
              </li>
            </ul>
          </details>
        </template>
        <p v-else-if="plan && !needsDownload && !changed" class="hint">{{ remote ? `Already on ${target.name}.` : 'Files available locally.' }}</p>
        <p v-if="canCheck && !downloading" class="hint">Compare cached files with available checksums. Large files may take a few minutes. This keeps the weights in place.</p>
        <p v-if="job && jobMember" class="hint">On {{ jobMember.name }}.</p>
        <p v-if="jobError" class="error" role="alert">{{ jobError }}</p>
        <div class="actions">
          <button v-if="downloading" type="button" class="quiet" @click="cancel">{{ verifying ? 'Cancel check' : 'Cancel the download' }}</button>
          <button v-else-if="needsDownload || (!verifying && ['cancelled', 'error'].includes(job?.status))" type="button" class="primary" :disabled="blocked" @click="download">
            {{ !verifying && ['cancelled', 'error'].includes(job?.status) ? 'Resume the download' : remote ? `Download to ${target.name}` : 'Download' }}
          </button>
          <button v-if="canCheck && !downloading" type="button" class="quiet" data-testid="verify-cache" @click="verify">Check cached files</button>
        </div>
      </li>

      <li v-if="!picking" :class="{ done: entry && (entry.state === 'ready' || entry.state === 'busy') }">
        <h3>Load</h3>
        <fieldset v-if="variants.length > 1" class="choices">
          <legend class="sr-only">Precision</legend>
          <label v-for="(v, i) in variants" :key="v.label" class="choice">
            <input v-model="variant" type="radio" :value="i" />
            <span>
              <strong>{{ v.label === 'bf16' ? 'As stored (bf16)' : v.label.replace('--quant ', '') + ' (quantized at load)' }}</strong>
              <small>{{ v.memory_gb.toFixed(1) }} GB in memory, {{ v.accelerator || (v.runs_on === 'streamed' ? 'streamed from disk' : `on the ${v.runs_on === 'gpu' ? 'GPU' : v.runs_on === 'cpu' ? 'CPU' : 'machine'}`) }}{{ v.decode_tok_s ? `, ~${v.decode_tok_s.toFixed(0)} tokens/s` : '' }}{{ v.recommended ? ' — recommended' : '' }}</small>
            </span>
          </label>
        </fieldset>
        <label v-else-if="!model && guessChat && !spec.includes(':') && !/\.gguf$/i.test(spec)" class="inline">
          Precision (chat models)
          <select v-model="quant">
            <option value="">As stored</option>
            <option value="q8">8-bit (q8)</option>
            <option value="q4">4-bit (q4)</option>
          </select>
        </label>
        <ChatLoadSettings v-if="guessChat" v-model="tuning" :defaults="remote ? undefined : store.status?.chat_defaults" />
        <details v-if="isolator" class="more">
          <summary>Voice isolation checkpoint</summary>
          <label class="block">Processing mode
            <select class="field" v-model="tuning.mode">
              <option :value="undefined">Default (offline)</option>
              <option value="offline">Offline</option>
              <option value="streaming">Realtime</option>
            </select>
          </label>
          <p class="hint">Offline uses overlapping windows. Realtime uses a limited look-ahead. Both accept a complete recording in Isolate.</p>
          <label class="block">Weight precision
            <select class="field" v-model="tuning.precision">
              <option :value="undefined">Default (float32)</option>
              <option value="f32">32-bit float</option><option value="bf16">16-bit bfloat</option>
            </select>
          </label>
          <p class="hint">Bfloat16 saves memory and can change the output.</p>
          <label class="block">Device
            <select class="field" v-model="tuning.device">
              <option :value="undefined">Server default</option>
              <option value="cpu">CPU</option><option value="cuda">CUDA</option>
              <option value="metal">Metal</option><option value="vulkan">Vulkan</option>
            </select>
          </label>
          <p v-if="tuning.device" class="hint">The first model sets the process device. A running server may already have chosen one.</p>
        </details>
        <AdapterSettings v-if="allowAdapters" v-model="adapters" :choose="!model" />
        <details class="more">
          <summary>Name and options</summary>
          <label class="block">Name clients use (default: the spec) <input v-model="alias" class="field" type="text" :placeholder="spec" spellcheck="false" /></label>
          <label class="block">Model options (KEY=VALUE, comma separated)<input v-model="extra" class="field" type="text" placeholder="think=1, max_context=8192, device=cpu" spellcheck="false" /></label>
          <p class="hint">The options of <code>oxinfer serve --model</code>: <code>kind</code>, <code>system</code>, <code>think</code>, <code>max_tokens</code>, the engine’s (<code>device</code>, <code>mmap</code>, <code>mtp</code>, …) or the loader’s.</p>
        </details>
        <p v-if="parsed.error" class="error" role="alert">{{ parsed.error }}</p>
        <p v-else-if="locating" class="hint" role="status">Checking cluster placement…</p>
        <p v-if="entry" :class="['status', entry.state === 'ready' || entry.state === 'busy' ? 'ready' : entry.state === 'error' ? 'error' : '']" role="status">{{ loadLine(entry) }}</p>
        <p v-if="clustered && entry && store.placed[loadedId]" class="hint" role="status">{{ store.placed[loadedId] }}</p>
        <p v-if="loadError && entry?.state !== 'error'" class="error" role="alert">{{ loadError }}</p>
        <div class="actions">
          <button v-if="!entry || entry.state === 'error' || entry.state === 'unloaded' || entry.state === 'cancelled'" type="button" class="primary" :disabled="submitting || locating || !!parsed.error || downloading || (!plan && !planError)" @click="load">
            {{ needsDownload ? 'Download and load' : 'Load' }}{{ remote ? ` on ${target.name}` : '' }}
          </button>
          <button v-if="entry && (entry.state === 'ready' || entry.state === 'busy') && entry.kind" type="button" class="primary" @click="emit('use', entry.kind, entry.id)">Use it</button>
          <span v-if="loadMoving" class="hint">You can close this: it keeps loading.</span>
        </div>
      </li>
    </ol>
  </dialog>
</template>

<style scoped>
.setup {
  width: min(44rem, calc(100vw - 2rem));
}
.setup-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 1rem;
}
.setup-head h2 {
  margin: 0;
  font-size: 1.05rem;
  overflow-wrap: anywhere;
}
.steps {
  margin: 1rem 0 0;
  padding: 0;
  list-style: none;
  counter-reset: step;
}
.steps > li {
  position: relative;
  padding: 0 0 1.1rem 2.2rem;
  counter-increment: step;
  overflow-wrap: anywhere;
}
.steps > li::before {
  content: counter(step);
  position: absolute;
  left: 0;
  top: 0.05rem;
  width: 1.5rem;
  height: 1.5rem;
  border-radius: 50%;
  border: 1px solid var(--line);
  display: grid;
  place-items: center;
  font-family: var(--display);
  font-size: 0.85rem;
  font-weight: 650;
}
.steps > li.done::before {
  content: '✓';
  background: var(--verdigris-deep);
  border-color: var(--verdigris-deep);
  color: var(--paper);
}
.steps > li.warning::before {
  content: '!';
  color: var(--copper);
  border-color: currentColor;
}
.problems {
  margin-top: 0.3rem;
}
.steps h3 {
  margin: 0 0 0.3rem;
  font-family: var(--display);
  font-size: 1rem;
  font-weight: 650;
}
.steps p {
  margin: 0.3rem 0 0;
}
.ggufs {
  margin-top: 0.8rem;
}
.ggufs h4 {
  margin: 0;
}
.ggufs .field {
  width: 100%;
  margin-top: 0.5rem;
}
.ggufs ul {
  margin: 0.5rem 0;
  max-height: 16rem;
  overflow: auto;
}
.ggufs li button {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  overflow-wrap: anywhere;
  width: 100%;
  gap: 0.2rem 0.5rem;
  padding: 0.45rem 0.55rem;
  background: transparent;
  color: inherit;
  text-align: left;
  font-size: 0.88rem;
  border: 1px solid transparent;
}
.ggufs li button:hover,
.ggufs li button[aria-current] {
  border-color: var(--verdigris);
  opacity: 1;
}
.ggufs .hint {
  grid-column: 1 / -1;
}
.files ul {
  max-height: 12rem;
  overflow: auto;
  font-size: 0.82rem;
}
.files li {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 1rem;
}
.files .num {
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.accel {
  font-size: 0.92rem;
}
.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  align-items: center;
}
.actions .primary,
.actions .quiet {
  margin-top: 0.6rem;
}
.actions .hint {
  margin-top: 0.6rem;
}
</style>
