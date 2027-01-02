<script setup>
// Episode metadata only. The profile logs and adapters remain on the
// server. Filter by explicit IDs without putting them in browser history.
import { computed, onBeforeUnmount, onMounted, ref, useId } from 'vue';
import { modelsOf, store } from '../lib/native.js';
import SettingsPanel from './SettingsPanel.vue';
import ProfileOutcome from './ProfileOutcome.vue';
import CopyText from './CopyText.vue';

const props = defineProps({ initial: Object });
const models = computed(() => modelsOf('language').filter(m => !m.remote));
const modelList = useId();
const profileList = useId();
const empty = { model: '', profile: '', session: '', order: 'desc' };
const filters = ref({ ...empty, ...props.initial });
const applied = ref({ ...filters.value });
const scope = computed(() => {
  const { model, profile, session } = applied.value;
  return [model, profile && '@' + profile, session && 'Session ' + session].filter(Boolean).join(' · ') || 'All profiles';
});
const entries = ref([]);
const profiles = ref([]);
const selected = ref([]);
const more = ref(false);
const cursors = ref([]);
const reading = ref(false);
const writing = ref(false);
const busy = computed(() => reading.value || writing.value);
const error = ref('');
const profileError = ref('');
const notice = ref('');
const pane = ref(null);
const controller = new AbortController();
onBeforeUnmount(() => controller.abort());
onMounted(apply);

async function listProfiles() {
  const { model } = applied.value;
  profileError.value = '';
  profiles.value = [];
  if (!models.value.some(m => m.id === model)) return;
  try {
    profiles.value = (await store.api.get(store.api.profilesPath(model), { signal: controller.signal })).data;
  } catch (e) {
    profileError.value = e.message;
  }
}
async function load(nextCursors, reset = false) {
  if (busy.value) return;
  error.value = notice.value = '';
  reading.value = true;
  if (reset) {
    selected.value = entries.value = [];
    more.value = false;
    cursors.value = [];
  }
  const refresh = reset && listProfiles();
  try {
    const params = new URLSearchParams({ limit: 25 });
    for (const [key, value] of Object.entries(applied.value)) if (value) params.set(key, value);
    if (nextCursors.length) params.set('after', nextCursors.at(-1));
    const result = await store.api.get('v1/episodes?' + params, { signal: controller.signal });
    entries.value = result.data;
    more.value = result.has_more;
    selected.value = [];
    cursors.value = nextCursors;
    if (pane.value) pane.value.scrollTop = 0;
  } catch (e) {
    error.value = e.message;
  } finally {
    await refresh;
    reading.value = false;
  }
}
function apply() {
  if (busy.value) return;
  applied.value = { ...filters.value };
  load([], true);
}
function show(filter) {
  filters.value = { ...empty, ...filter };
  apply();
}
function recorded(data) {
  const byId = new Map(data.map(o => [o.id, o]));
  for (const row of entries.value) {
    if (!byId.has(row.id)) continue;
    row.outcomes++;
    row.outcome = byId.get(row.id);
    const profile = profiles.value.find(p => p.profile === row.profile && p.model === row.model);
    if (profile) profile.outcomes++;
  }
  selected.value = [];
  notice.value = data.length === 1 ? 'Recorded 1 outcome.' : 'Recorded ' + data.length + ' outcomes.';
}
async function removeAdapter(p) {
  if (busy.value || !p.adapter || p.model !== applied.value.model ||
      !/^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}$/.test(p.profile)) return;
  if (!window.confirm('Permanently delete the adapter for ' + p.model + '@' + p.profile +
    '? The next request uses the base model. Episode and outcome logs stay on disk.')) return;
  writing.value = true;
  error.value = notice.value = '';
  try {
    const path = store.api.profilesPath(p.model) + '/' + p.profile + '/adapter';
    const result = await (await store.api.raw(path, { method: 'DELETE' })).json();
    notice.value = result.deleted ? 'Adapter deleted.' : 'The adapter was already absent.';
    await listProfiles();
  } catch (e) {
    error.value = e.message;
  } finally {
    writing.value = false;
  }
}
</script>

<template>
  <main class="layout">
    <SettingsPanel label="Episode filters" :summary="scope">
      <section>
        <h2>Learning profiles</h2>
        <p class="hint">To log a conversation, turn on a learning profile in Chat before sending the first message. A separate offline trainer builds the adapter.</p>
        <p class="hint" v-if="store.status?.cluster">This page shows only this member’s logs. Review remote profiles on the member that served them.</p>
        <form @submit.prevent="apply">
          <label class="block">Model ID
            <input class="field" :list="modelList" v-model="filters.model" placeholder="All models" spellcheck="false" autocomplete="off" />
          </label>
          <datalist :id="modelList"><option v-for="m of models" :key="m.id" :value="m.id" /></datalist>
          <label class="block">Profile
            <input class="field" :list="profileList" v-model="filters.profile" placeholder="All profiles" spellcheck="false" autocomplete="off" />
          </label>
          <datalist :id="profileList"><option v-for="p of profiles" :key="p.profile" :value="p.profile" /></datalist>
          <label class="block">Session ID
            <input class="field" v-model="filters.session" placeholder="All sessions" spellcheck="false" autocomplete="off" />
          </label>
          <label class="block">Order
            <select class="field" v-model="filters.order"><option value="desc">Newest first</option><option value="asc">Oldest first</option></select>
          </label>
          <div class="actions">
            <button type="submit" class="primary" :disabled="busy">Apply filters</button>
            <button type="button" class="quiet" :disabled="busy" @click="show()">Clear filters</button>
          </div>
        </form>
      </section>
      <p v-if="profileError" class="error" role="alert">Could not list profiles. {{ profileError }}</p>
      <section v-if="profiles.length">
        <h2>Profiles for {{ applied.model }}</h2>
        <article v-for="p of profiles" :key="p.id" class="profile">
          <button type="button" class="link" @click="show({ model: p.model, profile: p.profile })" :disabled="busy">@{{ p.profile }}</button>
          <p class="hint">{{ p.episodes }} episodes · {{ p.outcomes }} outcomes</p>
          <details v-if="p.adapter">
            <summary>Adapter available</summary>
            <p class="hint">Version {{ p.adapter.version }}</p>
            <button type="button" class="quiet danger" :disabled="busy" @click="removeAdapter(p)">Delete adapter…</button>
          </details>
          <p v-else class="hint">Base model</p>
        </article>
      </section>
    </SettingsPanel>

    <section ref="pane" class="pane">
      <div class="stack">
        <h2>Episodes</h2>
        <div class="row-actions wrap">
          <span>{{ scope }}</span>
          <button type="button" class="link" @click="load([], true)" :disabled="busy">Refresh</button>
          <button type="button" class="link" v-if="applied.model || applied.profile || applied.session" @click="show()" :disabled="busy">Show all</button>
        </div>
        <p class="hint">One episode per reply or tool round. Prompt and reply text stay out of this view.</p>
        <p v-if="notice" role="status" class="plain">{{ notice }}</p>
        <p v-if="error" role="alert" class="error">{{ error }}</p>
        <p v-if="reading" role="status" class="plain">Checking logs…</p>
        <p v-else-if="!entries.length && !error" class="plain">No episodes match these filters.</p>
        <template v-if="entries.length">
          <div class="row-actions wrap">
            <button type="button" class="quiet" :disabled="busy" @click="selected = entries.map(e => e.id)">Select page</button>
            <button type="button" class="quiet" :disabled="busy" @click="selected = entries.filter(e => !e.outcomes).map(e => e.id)">Select unrated on page</button>
            <button type="button" v-if="selected.length" class="link" @click="selected = []" :disabled="busy">Clear selection</button>
          </div>
          <ProfileOutcome v-if="selected.length" :ids="selected" @busy="writing = $event" @recorded="recorded" />
          <article v-for="e of entries" class="episode" :key="e.id">
            <label class="choice">
              <input type="checkbox" v-model="selected" :value="e.id" :disabled="busy" :aria-label="'Rate ' + e.id" />
              <span><strong>{{ e.model }}@{{ e.profile }}</strong>
                <small>{{ new Date(e.time * 1000).toLocaleString() }} · {{ e.adapter ? 'Adapter used' : 'Base model' }}</small>
              </span>
            </label>
            <p class="hint">{{ e.prompt_tokens }} prompt tokens · {{ e.completion_tokens }} reply tokens · {{ e.finish_reason }}</p>
            <div class="row-actions wrap">
              <code>{{ e.id }}</code>
              <CopyText :text="e.id" label="Copy episode ID" />
              <button type="button" class="link" :disabled="busy" @click="show({ model: e.model, profile: e.profile })">Show profile</button>
              <button v-if="e.session" type="button" class="link" :disabled="busy"
                @click="show({ model: e.model, profile: e.profile, session: e.session })">Show session</button>
            </div>
            <template v-if="e.outcome">
              <p class="plain">Reward {{ e.outcome.reward }}<template v-if="e.outcome.kind"> · {{ e.outcome.kind }}</template>
                <span v-if="e.outcomes > 1" class="hint"> · Latest of {{ e.outcomes }}</span>
              </p>
              <p v-if="e.outcome.note" class="hint note">{{ e.outcome.note }}</p>
            </template>
            <p v-else class="hint">Unrated</p>
          </article>
        </template>
        <div v-if="more || cursors.length" class="row-actions wrap">
          <button type="button" class="quiet" :disabled="!cursors.length || busy" @click="load(cursors.slice(0, -1))">Previous page</button>
          <span>Page {{ cursors.length + 1 }}</span>
          <button type="button" class="quiet" :disabled="!more || busy" @click="load([...cursors, entries.at(-1).id])">Next page</button>
        </div>
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack { max-width: 55rem; overflow-wrap: anywhere; }
.profile, .episode { border: 1px solid var(--line); border-radius: .65rem; padding: .8rem 1rem; background: var(--surface); }
.profile { margin-top: .5rem; }
.row-actions { align-items: center; }
.episode .row-actions, .profile details { margin: .4rem 0; font-size: .9rem; }
.note { white-space: pre-wrap; }
details summary { cursor: pointer; }
</style>
