<script setup>
// A routing preview is a snapshot. It must never follow the normal cluster
// polling loop or reserve one of the sessions that it describes.
import { onBeforeUnmount, onDeactivated, ref, shallowRef, useId } from 'vue';
import { fmtSecs, store } from '../lib/native.js';

const props = defineProps({ model: String });
const panel = useId();
const open = ref(false);
const pending = ref(false);
const error = ref('');
const snapshot = shallowRef(null);
let controller;

function close() {
  controller?.abort();
  open.value = pending.value = false;
  snapshot.value = null;
  error.value = '';
}
onBeforeUnmount(close);
onDeactivated(close);

async function preview() {
  if (pending.value || !store.status?.admin) return;
  open.value = pending.value = true;
  snapshot.value = null;
  error.value = '';
  controller = new AbortController();
  const { signal } = controller;
  try {
    const data = await store.api.post('v1/cluster/models/route', { model: props.model }, { signal });
    if (signal.aborted) return;
    if (data.model !== props.model || !Array.isArray(data.candidates) || !Number.isFinite(data.horizon_tokens)) throw new Error('Unexpected routing preview from the server.');
    snapshot.value = { ...data, time: new Date().toLocaleTimeString() };
  } catch (e) {
    if (!signal.aborted) error.value = e.status === 404
      ? 'Routing preview is unavailable. Check the model ID and server version.' : e.message;
  } finally {
    if (!signal.aborted) pending.value = false;
  }
}

const states = { ready: 'Ready', queued: 'Queued', load: 'Load first', download: 'Download first' };
function estimate(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return 'No time estimate';
  return seconds < 60 ? seconds.toFixed(1) + ' s' : fmtSecs(seconds);
}
</script>

<template>
  <div class="route">
    <button type="button" class="link" :aria-expanded="open" :aria-controls="panel"
      :aria-label="(open ? 'Hide routing for ' : 'Preview routing for ') + model" @click="open ? close() : preview()">
      {{ open ? 'Hide routing' : 'Preview routing' }}
    </button>
    <section v-if="open" :id="panel" :aria-label="'Routing preview for ' + model" :aria-busy="pending">
      <div class="headline">
        <span v-if="pending" role="status">Checking the next route…</span>
        <p v-else-if="error" class="error" role="alert">{{ error }}</p>
        <span v-else-if="snapshot?.candidates.length" role="status">Likely next host · <strong>{{ snapshot.candidates[0].name }}</strong></span>
        <span v-else role="status">No listed copy is available for a new chat.</span>
        <button type="button" class="link" :disabled="pending" :aria-label="'Refresh routing for ' + model" @click="preview">Refresh</button>
      </div>
      <template v-if="snapshot">
        <p class="hint">Snapshot at {{ snapshot.time }} for a new chat with no history, prompt reuse or adapters. No session is reserved.</p>
        <ol v-if="snapshot.candidates.length" class="plain">
          <li v-for="(node, i) in snapshot.candidates" :key="node.id">
            <span class="rank" aria-hidden="true">{{ i + 1 }}</span>
            <div>
              <strong>{{ node.name }}</strong>
              <span v-if="node.local" class="hint"> · here</span>
              <div v-if="node.device" class="hint">{{ node.device }}</div>
            </div>
            <div>
              <span>{{ states[node.state] || node.state }}</span>
              <div v-if="node.parallel > 0 && Number.isFinite(node.available)" class="hint">{{ node.available }} of {{ node.parallel }} sessions free</div>
              <div v-if="node.requests" class="hint">{{ node.requests }} {{ node.requests === 1 ? 'request' : 'requests' }}</div>
              <div v-if="node.never" class="warn">Exceeds memory budget</div>
              <div v-if="node.suspect" class="warn">Recent stall</div>
              <div v-if="node.draining" class="warn">Draining</div>
            </div>
            <div class="timing">
              <strong>{{ estimate(node.finish_seconds) }}</strong>
              <div v-if="Number.isFinite(node.tokens_per_sec) && node.tokens_per_sec > 0" class="hint">{{ node.tokens_per_sec.toFixed(1) }} tok/s</div>
              <div v-if="node.basis" class="hint">{{ node.basis }}</div>
            </div>
          </li>
        </ol>
        <p v-if="snapshot.candidates.length" class="hint">Routing order for {{ snapshot.horizon_tokens.toLocaleString() }} generated tokens. Finish times include estimated loading and queue delays. A free session can take priority when times are close.</p>
      </template>
    </section>
  </div>
</template>

<style scoped>
.route { margin-top: .4rem; font-size: .9rem; }
section { margin-top: .45rem; padding: .8rem 1rem; border: 1px solid var(--line); background: var(--surface); border-radius: .5rem; }
.headline { display: flex; align-items: baseline; gap: .5rem; justify-content: space-between; flex-wrap: wrap; }
.headline strong { color: var(--verdigris-deep); }
.headline p { margin: 0; }
.hint { margin: .3rem 0 0; }
ol { margin: .75rem 0; }
li { display: grid; grid-template-columns: auto minmax(0, 1fr) minmax(0, 1.1fr) minmax(0, 1fr); gap: .65rem;
  padding: .6rem 0; border-top: 1px solid var(--line); }
.rank { color: var(--muted); min-width: 1.9em; border-radius: 50%; border: 1px solid var(--line); align-self: start; text-align: center; }
li:first-child .rank { color: var(--paper); background: var(--verdigris-deep); border-color: transparent; }
.timing { text-align: right; }
.warn { color: var(--copper); }
@media (max-width: 960px) {
  section { padding: .65rem; }
  li { grid-template-columns: auto minmax(0, 1fr) minmax(0, 1fr); gap: .4rem; }
  li > div:first-of-type { grid-column: 2 / 4; }
  li > div:nth-of-type(2) { grid-column: 2; }
}
</style>
