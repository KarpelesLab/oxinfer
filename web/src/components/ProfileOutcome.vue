<script setup>
// Always use explicit reply IDs. A session can include retries, revisions,
// cancelled replies and other episodes that the person rating cannot see.
import { computed, ref } from 'vue';
import { store } from '../lib/native.js';

const props = defineProps({ ids: { type: Array, required: true } });
const emit = defineEmits(['recorded', 'busy']);
const reward = ref('');
const kind = ref('');
const note = ref('');
const busy = ref(false);
const error = ref('');
const valid = computed(() => props.ids.length && Number.isFinite(reward.value) && Math.abs(reward.value) <= 1);
async function record() {
  if (busy.value || !valid.value) return;
  busy.value = true;
  emit('busy', true);
  error.value = '';
  try {
    const { data } = await store.api.post('v1/outcomes', {
      ids: props.ids, reward: reward.value,
      kind: kind.value.trim() || undefined, note: note.value.trim() || undefined,
    });
    emit('recorded', data);
    reward.value = '';
    kind.value = note.value = '';
  } catch (e) {
    error.value = e.code === 'episode_not_found'
      ? 'This server has no matching episode. Check the member that ran the profile.'
      : e.message;
  } finally {
    busy.value = false;
    emit('busy', false);
  }
}
</script>

<template>
  <form @submit.prevent="record">
    <div class="row-actions wrap">
      <label class="inline">Reward <input type="number" min="-1" max="1" step="any" class="num" placeholder="−1 to 1" v-model.number="reward" required :disabled="busy" /></label>
      <button type="button" class="quiet" :disabled="busy" @click="reward = -1">Bad (−1)</button>
      <button type="button" class="quiet" :disabled="busy" @click="reward = 1">Good (+1)</button>
    </div>
    <label class="block">Kind (optional)<input class="field" v-model="kind" placeholder="e.g. tests" :disabled="busy" /></label>
    <label class="block">Note (optional)<textarea class="field" v-model="note" rows="2" :disabled="busy" /></label>
    <p class="hint">The server saves each outcome on disk. The latest counts for training.</p>
    <button class="primary" type="submit" :disabled="!valid || busy">{{ busy ? 'Recording…' : 'Record outcome' }}
      for {{ ids.length }} {{ ids.length === 1 ? 'episode' : 'episodes' }}</button>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
  </form>
</template>

<style scoped>
form { max-width: 35rem; padding: .5rem 0; }
.primary { margin-top: .5rem; }
</style>
