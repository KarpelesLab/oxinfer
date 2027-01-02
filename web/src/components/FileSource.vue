<script setup>
// A file from this tab, chosen without reading the bytes back into the browser.
import { computed, inject, ref, onActivated, onMounted, onBeforeUnmount, onDeactivated, watch } from 'vue';
import { store, fmtBytes } from '../lib/native.js';
import { expired, linkExpired } from '../lib/files.js';
const props = defineProps({ target: String, accept: String, label: { type: String, default: 'Use temporary file' } });
const emit = defineEmits(['pick', 'recordings']);
function accepts(f) {
  return !props.accept || props.accept.split(',').some((type) =>
    type.startsWith('.') ? f.name.toLowerCase().endsWith(type) : f.type === type || f.type.startsWith(type + '/'));
}
const files = computed(() => store.api?.files?.items.filter(f => !expired(f) && accepts(f)) || []);
const opening = inject('openingFile', null);
const expandSettings = inject('expandSettings', null);
function receive() {
  const incoming = opening?.value;
  if (!incoming || incoming.target !== props.target) return;
  const batch = props.target === 'transcription' && incoming.recordings;
  if (!(batch || [incoming.file]).every(item =>
    item instanceof File ? accepts(item) : files.value.some(f => f.file_id === item.file_id))) return;
  opening.value = null;
  expandSettings?.();
  if (batch) emit('recordings', batch);
  else emit('pick', incoming.file, incoming.mask);
}
onMounted(receive);
onActivated(receive);

const error = ref('');
let controller;
const pending = ref(false);
function cancel() {
  controller?.abort();
  pending.value = false;
  error.value = '';
}
onBeforeUnmount(cancel);
onDeactivated(cancel);
watch(() => [props.target, props.accept], cancel);
defineExpose({ cancel });

async function pick(event) {
  const file = files.value.find((f) => f.file_id === event.target.value);
  event.target.value = '';
  cancel();
  if (!file || expired(file)) return;
  controller = new AbortController();
  const { signal } = controller;
  pending.value = linkExpired(file);
  try {
    const item = pending.value ? await store.api.files.lookup(file.file_id, signal) : file;
    if (!signal.aborted) emit('pick', item);
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) pending.value = false;
  }
}
</script>

<template>
  <select v-if="files.length" class="field reuse" :aria-label="label" @change="pick">
    <option value="">{{ label }}…</option>
    <option v-for="f in files" :key="f.file_id" :value="f.file_id">{{ f.name }} · {{ fmtBytes(f.size) }} · {{ f.file_id.slice(-8) }}</option>
  </select>
  <span v-if="pending" class="hint" role="status">Refreshing file link…</span>
  <span v-if="error" role="alert" class="error">{{ error }}</span>
</template>

<style scoped>
.reuse { width: auto; max-width: min(100%, 21rem); min-width: 0; }
</style>
