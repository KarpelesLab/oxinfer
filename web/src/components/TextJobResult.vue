<script setup>
// Small results arrive in the job. A large one can be a temporary file.
// Wait for an explicit action to fetch it, particularly in the job list.
import { computed, onBeforeUnmount, onDeactivated, ref, shallowRef, watch } from 'vue';
import { fmtBytes, store } from '../lib/native.js';
import CopyText from './CopyText.vue';
import OcrResult from './OcrResult.vue';
import OpenWith from './OpenWith.vue';
import TranscriptResult from './TranscriptResult.vue';

const props = defineProps({
  data: { type: [Object, Array], required: true },
  ocr: Boolean, image: String, name: String, player: Object, index: Number, secs: Number, format: String,
  answer: Boolean, languages: Boolean, chooseLanguage: Function,
});
const descriptor = computed(() => props.data.file_id ? props.data : null);
const file = shallowRef(null);
const content = shallowRef(null);
const result = computed(() => descriptor.value ? content.value : props.data);
const error = ref('');
const loading = ref(false);
const maxPreview = 8 * 1024 * 1024;
const ext = computed(() => {
  const item = descriptor.value;
  if (!item) return '';
  const format = item.response_format || props.format;
  if (format === 'json' || format === 'verbose_json' || item.content_type?.startsWith('application/json')) return 'json';
  return { srt: 'srt', vtt: 'vtt', markdown: 'md', text: 'txt' }[format] || item.filename?.match(/\.(json|srt|vtt|md)$/i)?.[1]?.toLowerCase() || 'txt';
});
let request;
function cancel() {
  request?.abort();
  loading.value = false;
}
onBeforeUnmount(cancel);
onDeactivated(cancel);
watch(descriptor, data => {
  cancel();
  file.value = content.value = null;
  error.value = '';
  if (!data) return;
  try {
    if (data.status === 'unavailable') throw new Error('This result file expired or was removed.');
    const name = (props.ocr ? 'document.' : props.languages ? 'languages.' : props.answer ? 'answer.' : 'transcript.') + ext.value;
    file.value = store.api.files.remember(data, { name });
  } catch (e) {
    error.value = e.message;
  }
}, { immediate: true });

async function open() {
  request = new AbortController();
  const { signal } = request;
  loading.value = true;
  error.value = '';
  try {
    const bytes = await store.api.files.bytes(file.value, signal);
    if (signal.aborted) return;
    if (bytes.byteLength > maxPreview) throw new Error('Download this file to view the full result.');
    const text = new TextDecoder().decode(bytes);
    const data = ext.value === 'json' ? JSON.parse(text) : { text, response_format: descriptor.value.response_format };
    if (!data || typeof data !== 'object' || data.file_id || (props.ocr && typeof data.text !== 'string')) {
      throw new Error('The server returned an unexpected document.');
    }
    content.value = data;
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) loading.value = false;
  }
}
</script>

<template>
  <template v-if="file">
    <div class="row-actions wrap">
      <a class="link" :href="file.download_url" :download="file.name" referrerpolicy="no-referrer">Download {{ file.name }}</a>
      <span class="hint" v-if="file.size">{{ fmtBytes(file.size) }}</span>
      <CopyText :text="file.file_id" label="Copy result file ID" caption="Copy file ID" />
      <OpenWith v-if="file.type.startsWith('text/')" :file="file" />
      <button v-if="loading" type="button" class="link" @click="cancel">Cancel preview</button>
      <button v-else-if="content" type="button" class="link" @click="content = null">Close preview</button>
      <button v-else-if="file.size <= maxPreview" type="button" class="link" @click="open">Open result here</button>
    </div>
    <p class="hint">The server saved this large result in a temporary file. Download it before it expires. Previews are available up to 8 MiB.</p>
  </template>
  <p v-if="error" role="alert" class="error">{{ error }}</p>
  <template v-if="result">
    <OcrResult v-if="ocr" :page="result" :image="image" />
    <TranscriptResult v-else :data="result" :name="name" :player="player" :index="index" :secs="secs" :format="format"
      :answer="answer" :languages="languages" :choose-language="chooseLanguage" />
  </template>
</template>
