<script setup>
// Enable logging only on an empty conversation. A later turn sends the
// full history, so opting in mid-conversation would also log earlier turns.
import { computed, onBeforeUnmount, ref, useId } from 'vue';
import { allModels, store } from '../lib/native.js';

const props = defineProps({ model: String, profile: Object, locked: Boolean });
const emit = defineEmits(['change']);
const list = useId();
const name = ref('');
const profiles = ref([]);
const loading = ref(false);
const error = ref('');
const current = computed(() => profiles.value.find(p => p.profile === (props.profile?.name || name.value)));
const issue = computed(() => {
  if (!name.value) return '';
  if (!/^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}$/.test(name.value)) {
    return 'Use up to 64 letters (A–Z, a–z), digits, dots, underscores or hyphens. Start with a character other than a dot.';
  }
  return allModels().some(m => m.id === props.model + '@' + name.value) ? 'This name would select another model. Choose a different name.' : '';
});
const controller = new AbortController();
onBeforeUnmount(() => controller.abort());
async function refresh() {
  if (loading.value) return;
  loading.value = true;
  error.value = '';
  try {
    const path = store.api.profilesPath(props.model);
    profiles.value = (await store.api.get(path, { signal: controller.signal })).data;
  } catch (e) {
    error.value = e.message;
  } finally {
    loading.value = false;
  }
}
function enable() {
  if (props.locked || !name.value || issue.value) return;
  const nonce = crypto.getRandomValues(new Uint8Array(16));
  emit('change', { name: name.value, session: 'web-' + Array.from(nonce, b => b.toString(16).padStart(2, '0')).join('') });
}
</script>

<template>
  <details class="more" @toggle="$event.target.open && refresh()">
    <summary>Learning profile · {{ profile ? '@' + profile.name : 'Off' }}</summary>
    <p class="hint">With a profile, the server writes the full prompt and reply tokens to disk for offline training.
      This includes system instructions, earlier turns, reasoning and tool use. Keep private data out of this chat.</p>
    <p class="hint" v-if="store.status.cluster">A profile can live on another member. This server only lists and rates its own replies.</p>
    <p class="hint" v-if="locked">Start a new conversation to change the profile or turn logging off. Saved episodes stay on disk.</p>
    <form v-else-if="!profile" @submit.prevent="enable">
      <label class="block">Profile name
        <input class="field" type="text" autocomplete="off" spellcheck="false" :list="list" v-model="name" placeholder="Choose or create a profile" />
      </label>
      <datalist :id="list">
        <option v-for="p of profiles" :key="p.profile" :value="p.profile">{{ p.episodes }} replies</option>
      </datalist>
      <p v-if="issue" class="error" role="alert">{{ issue }}</p>
      <p class="hint" v-else-if="!current && !loading">A new profile starts with the first logged reply.</p>
      <button type="submit" class="quiet" :disabled="!name || !!issue || loading">Use profile and log replies</button>
    </form>
    <button type="button" class="quiet" v-else @click="emit('change', null)">Turn off logging</button>
    <p v-if="current" class="hint">{{ current.episodes }} episodes · {{ current.outcomes }} outcomes ·
      {{ current.adapter ? 'Adapter available' : 'Base model' }}</p>
    <p v-if="error" class="error" role="alert">Could not list profiles. {{ error }}</p>
    <button type="button" class="link" @click="refresh" :disabled="loading">{{ loading ? 'Checking…' : 'Refresh profiles' }}</button>
  </details>
</template>

<style scoped>
.more { margin-top: 1rem; }
.quiet, .link { margin-top: .5rem; }
</style>
