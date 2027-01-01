<script setup>
import { writeClipboard } from '../lib/clipboard.js';
import { onBeforeUnmount, ref } from 'vue';

const props = defineProps({ text: String, label: String, caption: String });
const status = ref('');
let timer;
async function copy() {
  try {
    await writeClipboard(props.text);
    status.value = 'Copied';
  } catch {
    // Clipboard access often needs HTTPS on LAN addresses.
    status.value = 'Select the text to copy it';
  }
  clearTimeout(timer);
  timer = setTimeout(() => { status.value = ''; }, 2400);
}
onBeforeUnmount(() => clearTimeout(timer));
</script>
<template>
  <button type="button" class="link" :aria-label="label" @click="copy"><span aria-live="polite">{{ status || caption || 'Copy' }}</span></button>
</template>
