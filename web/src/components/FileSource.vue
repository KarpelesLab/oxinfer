<script setup>
// A file from this tab, chosen without reading the bytes back into the browser.
import { computed } from 'vue';
import { store, fmtBytes } from '../lib/native.js';
import { expired } from '../lib/files.js';
const props = defineProps({ accept: String, label: { type: String, default: 'Use temporary file' } });
const emit = defineEmits(['pick']);
const files = computed(() => store.api?.files?.items.filter((f) =>
  !expired(f) && (!props.accept || props.accept.split(',').some((type) => f.type.startsWith(type + '/')))) || []);
function pick(event) {
  const file = files.value.find((f) => f.file_id === event.target.value);
  event.target.value = '';
  if (file) emit('pick', file);
}
</script>

<template>
  <select v-if="files.length" class="field reuse" :aria-label="label" @change="pick">
    <option value="">{{ label }}…</option>
    <option v-for="f in files" :key="f.file_id" :value="f.file_id">{{ f.name }} · {{ fmtBytes(f.size) }}</option>
  </select>
</template>

<style scoped>
.reuse { width: auto; max-width: min(100%, 21rem); min-width: 0; }
</style>
