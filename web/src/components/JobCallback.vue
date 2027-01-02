<script setup>
import { computed, onBeforeUnmount, onDeactivated, onMounted } from 'vue';
import { callbackIssue } from '../lib/jobs.js';

// A null value closes the control. Never persist a receiver with a draft.
const address = defineModel({ type: String, default: null });
defineProps({ disabled: Boolean, video: Boolean, image: Boolean });
const issue = computed(() => callbackIssue(address.value));
const clear = () => { address.value = null; };
onMounted(() => window.addEventListener('pagehide', clear));
onBeforeUnmount(() => window.removeEventListener('pagehide', clear));
onDeactivated(clear);
</script>

<template>
  <div class="callback">
    <label class="inline">
      <input type="checkbox" :checked="address !== null" :disabled="disabled" @change="address = $event.target.checked ? '' : null" />
      Notify a service when this job ends
    </label>
    <template v-if="address !== null">
      <label class="block">Callback URL (optional)
        <input v-model="address" class="field" type="url" autocomplete="off" autocapitalize="none" spellcheck="false"
          placeholder="https://example.org/ready" aria-describedby="callback-hint" :aria-invalid="!!issue" :disabled="disabled" />
      </label>
      <p id="callback-hint" class="hint">Use an HTTPS address. Public destinations are allowed by default.
        The server sends one JSON POST with job details, status and {{ video ? 'paths to check the job and fetch a successful result' : 'a path to check the job' }}.
        It omits the prompt, generated content and API credentials. Leave blank to skip.
        <template v-if="video || image"> <strong>Run again</strong> skips notifications.</template>
      </p>
      <p v-if="issue" class="error" role="alert">{{ issue }}</p>
    </template>
  </div>
</template>

<style scoped>
.callback { max-width: 68ch; min-width: 0; }
.block { grid-template-columns: minmax(0, 1fr); }
input[type=url] { min-width: 0; }
</style>
