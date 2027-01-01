<script setup>
// A file from this tab, chosen without reading the bytes back into the browser.
import { computed, inject, ref, onActivated, onMounted, onBeforeUnmount } from 'vue';
import { store, fmtBytes } from '../lib/native.js';
import { expired, linkExpired } from '../lib/files.js';
const props = defineProps({ target: String, accept: String, label: { type: String, default: 'Use temporary file' } });
const emit = defineEmits(['pick']);
const files = computed(() => store.api?.files?.items.filter((f) =>
  !expired(f) && (!props.accept || props.accept.split(',').some((type) =>
    type.startsWith('.') ? f.name.toLowerCase().endsWith(type) : f.type === type || f.type.startsWith(type + '/')))) || []);
const opening = inject('openingFile', null);
const expandSettings = inject('expandSettings', null);
function receive() {
  const incoming = opening?.value;
  if (!incoming || incoming.target !== props.target ||
    !files.value.some(f => f.file_id === incoming.file.file_id)) return;
  opening.value = null;
  expandSettings?.();
  emit('pick', incoming.file);
}
onMounted(receive);
onActivated(receive);

const error = ref('');
const controller = new AbortController();
onBeforeUnmount(() => controller.abort());
async function pick(event) {
  const file = files.value.find((f) => f.file_id === event.target.value);
  event.target.value = '';
  error.value = '';
  if (!file) return;
  try {
    const item = linkExpired(file) ? await store.api.files.lookup(file.file_id, controller.signal) : file;
    if (!controller.signal.aborted) emit('pick', item);
  } catch (e) {
    if (!controller.signal.aborted) error.value = e.message;
  }
}
</script>

<template>
  <select v-if="files.length" class="field reuse" :aria-label="label" @change="pick">
    <option value="">{{ label }}…</option>
    <option v-for="f in files" :key="f.file_id" :value="f.file_id">{{ f.name }} · {{ fmtBytes(f.size) }} · {{ f.file_id.slice(-8) }}</option>
  </select>
  <span v-if="error" role="alert" class="error">{{ error }}</span>
</template>

<style scoped>
.reuse { width: auto; max-width: min(100%, 21rem); min-width: 0; }
</style>
