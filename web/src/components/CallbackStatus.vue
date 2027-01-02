<script setup>
import { callbackLabel } from '../lib/jobs.js';
defineProps({ job: { type: Object, required: true } });
</script>

<template>
  <span v-if="callbackLabel(job)" role="status" class="hint" :class="{ 'warn-text': job.callback_status === 'failed' }">
    {{ callbackLabel(job) }}
  </span>
</template>
