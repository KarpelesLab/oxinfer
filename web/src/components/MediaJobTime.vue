<script setup>
import { computed } from 'vue';
import { fmtSecs } from '../lib/native.js';

const props = defineProps({ job: { type: Object, required: true }, full: Boolean });
// Server wall time includes the queue and survives switching clients.
const elapsed = computed(() => {
  const ms = props.job.elapsed_ms;
  if (!Number.isFinite(ms) || ms < 0) return '';
  if (ms < 1000) return ms + ' ms';
  return ms < 60000 ? Number((ms / 1000).toFixed(2)) + ' s' : fmtSecs(ms / 1000);
});
const finished = computed(() => {
  const date = new Date(props.job.completed_at * 1000);
  return props.job.completed_at && Number.isFinite(date.valueOf()) ? date : null;
});
</script>

<template>
  <span v-if="elapsed" class="hint" title="Time on the server including the queue">{{ elapsed }} elapsed</span>
  <span v-if="full && finished" class="hint">Finished <time :datetime="finished.toISOString()">{{ finished.toLocaleString() }}</time></span>
</template>
