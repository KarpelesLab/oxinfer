<script setup>
import { computed, onBeforeUnmount, onDeactivated, onMounted, watch } from 'vue';
import { store } from '../lib/native.js';
import { callbackIssue } from '../lib/jobs.js';

// A null value closes the control. Never persist a receiver with a draft.
const address = defineModel({ type: String, default: null });
const props = defineProps({ disabled: Boolean, video: Boolean, image: Boolean });
const settings = computed(() => store.status?.job_callbacks);
const remote = computed(() => props.video && store.status?.cluster > 0);
const off = computed(() => settings.value?.enabled === false && !remote.value);
const issue = computed(() => callbackIssue(address.value));
const clear = () => { address.value = null; };
watch(off, disabled => { if (disabled) clear(); });
onMounted(() => window.addEventListener('pagehide', clear));
onBeforeUnmount(() => window.removeEventListener('pagehide', clear));
onDeactivated(clear);
</script>

<template>
  <p v-if="off" class="hint">Job notifications are disabled on this server.</p>
  <div v-else class="callback">
    <label class="inline">
      <input type="checkbox" :checked="address !== null" :disabled="disabled" @change="address = $event.target.checked ? '' : null" />
      Notify a service when this job ends
    </label>
    <template v-if="address !== null">
      <label class="block">Callback URL (optional)
        <input v-model="address" class="field" type="url" autocomplete="off" autocapitalize="none" spellcheck="false"
          placeholder="https://example.org/ready" aria-describedby="callback-hint" :aria-invalid="!!issue" :disabled="disabled" />
      </label>
      <p id="callback-hint" class="hint">Use an HTTPS address.
        <template v-if="settings?.enabled === false">This server has notifications disabled.</template>
        <template v-else-if="settings?.policy === 'restricted'">This server only allows approved destinations.</template>
        <template v-else-if="settings?.policy === 'public_https'">This server only allows public destinations.</template>
        <template v-else>Public destinations are allowed by default.</template>
        <template v-if="remote"> A remote video worker uses its own notification policy.</template>
        The {{ video ? 'worker' : 'server' }} sends one JSON POST with job details, status and {{ video ? 'paths to check the job and fetch a successful result' : 'a path to check the job' }}.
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
