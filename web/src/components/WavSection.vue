<script setup>
import { computed, ref, shallowRef, watch } from 'vue';
import { wavInfo, wavSection } from '../lib/wav.js';
import { fmtBytes } from '../lib/native.js';

const props = defineProps({ input: { type: Object, required: true } });
const emit = defineEmits(['selection']);
const info = shallowRef(null);
const reading = ref(false);
const enabled = ref(false);
const start = ref(0);
const end = ref('');
watch(() => props.input, async (file, _, cleanup) => {
  let current = true;
  cleanup(() => { current = false; });
  info.value = null;
  enabled.value = false;
  start.value = 0;
  end.value = '';
  reading.value = file instanceof Blob;
  if (!reading.value) return;
  try {
    const details = await wavInfo(file);
    if (!current) return;
    info.value = details;
    if (details?.duration > 60) end.value = 60;
  } catch {
    // Compressed and unusual WAVs still go through the server decoder.
  } finally {
    if (current) reading.value = false;
  }
}, { immediate: true });
const selection = computed(() => {
  if (reading.value) return null;
  if (!enabled.value || !info.value) return { file: props.input, duration: info.value?.duration, rate: info.value?.rate };
  try {
    return wavSection(props.input, info.value, start.value, end.value);
  } catch (e) {
    return { error: e.message };
  }
});
watch(selection, value => emit('selection', value), { immediate: true });
</script>

<template>
  <div v-if="info" class="range">
    <p class="hint">{{ info.duration.toFixed(2) }} s · {{ info.rate / 1000 }} kHz · {{ info.channels === 1 ? 'mono' : info.channels === 2 ? 'stereo' : info.channels + ' channels' }} · {{ info.bits }}-bit {{ info.float ? 'float' : 'PCM' }}</p>
    <label class="inline"><input type="checkbox" v-model="enabled" /> Use part of the WAV</label>
    <template v-if="enabled">
      <div class="row-actions wrap">
        <label class="inline">Start (s) <input type="number" min="0" :max="info.duration" step="any" class="num" placeholder="0" v-model.number="start" /></label>
        <label class="inline">End (s) <input type="number" min="0" :max="info.duration" step="any" class="num" :placeholder="info.duration.toFixed(3)" v-model.number="end" /></label>
      </div>
      <p v-if="selection.error" class="error" role="alert">{{ selection.error }}</p>
      <p v-else class="hint">Only the selected {{ selection.duration.toFixed(2) }} seconds ({{ fmtBytes(selection.file.size) }}) will be uploaded. Samples stay in the original format.</p>
    </template>
  </div>
</template>
