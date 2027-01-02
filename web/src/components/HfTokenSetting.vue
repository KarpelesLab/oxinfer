<script setup>
// A credential the server stores for its downloads, on every member of its cluster: the Hugging
// Face token (docs/server.md, "The Hugging Face token": gated and private repositories) or, with
// kind="civitai", the CivitAI API key ("The CivitAI API key": LoRA files CivitAI gives to a
// logged-in account only). A view of /v1/settings/hf-token or /v1/settings/civitai-key, for an
// admin. The server never answers the credential: this page shows whether one is set and its
// last four characters.
import { computed, onMounted, onUnmounted, ref } from 'vue';
import { store, fmtAgo } from '../lib/native.js';

const props = defineProps({ kind: { type: String, default: 'hf' } });
const KINDS = {
  hf: {
    setting: 'hf-token',
    title: 'Hugging Face token',
    word: 'token',
    label: 'Token',
    env: 'HF_TOKEN',
    placeholder: 'hf_…',
    purpose: 'For gated and private repositories: downloads are made with it',
    after: ' Accept each model’s license on huggingface.co with the token’s account.',
    knows: 'The hub knows it as',
    lost: 'Gated and private repositories can no longer be downloaded',
    how: 'A read token from huggingface.co/settings/tokens is enough. The server asks the hub whose it is',
  },
  civitai: {
    setting: 'civitai-key',
    title: 'CivitAI API key',
    word: 'key',
    label: 'Key',
    env: 'CIVITAI_TOKEN',
    placeholder: '',
    purpose: 'For LoRA files named civitai:MODEL@VERSION that CivitAI gives to a logged-in account only: downloads are made with it',
    after: '',
    knows: 'CivitAI knows it as',
    lost: 'Files CivitAI gives to a logged-in account only can no longer be downloaded',
    how: 'Create an API key at civitai.com/user/account. The server asks CivitAI whose it is',
  },
};
const k = KINDS[props.kind] || KINDS.hf;

const state = ref(null);
// The server has no such setting (an older release): nothing is shown.
const absent = ref(false);
const token = ref('');
const busy = ref('');
const error = ref('');
const notice = ref('');
let timer = null;

const readOnly = computed(() => store.status?.admin === false);
const others = computed(() => store.status?.cluster || 0);
const stored = computed(() => state.value?.stored || {});
// Typed into this page: over plain HTTP from another machine it crosses the network in the clear.
const plain = computed(() => location.protocol !== 'https:' && !['localhost', '127.0.0.1', '[::1]'].includes(location.hostname));

async function load() {
  if (document.hidden || absent.value) return;
  try {
    state.value = await store.api.credential(k.setting);
  } catch (e) {
    if (e.status === 404) absent.value = true;
    else if (!state.value) error.value = `The setting could not be read (${e.message}).`;
  }
}

function said(v) {
  if (v.validated && v.stored?.account) return `Saved. ${k.knows} ${v.stored.account}.`;
  return v.note ? `Saved, ${v.note}.` : 'Saved.';
}

async function save() {
  const t = token.value.trim();
  if (!t) return;
  busy.value = 'save';
  error.value = '';
  notice.value = '';
  try {
    state.value = await store.api.setCredential(k.setting, t);
    token.value = '';
    notice.value = said(state.value);
  } catch (e) {
    error.value = e.message;
  } finally {
    busy.value = '';
  }
}

async function clear() {
  const where = others.value ? 'this server and every other member of the cluster' : 'this server';
  if (!window.confirm(`Clear the ${k.title}? ${k.lost} by ${where}.`)) return;
  busy.value = 'clear';
  error.value = '';
  notice.value = '';
  try {
    state.value = await store.api.clearCredential(k.setting);
    notice.value = 'Cleared.';
  } catch (e) {
    error.value = e.message;
  } finally {
    busy.value = '';
  }
}

function onVisible() {
  if (!document.hidden) load();
}

onMounted(() => {
  load();
  timer = setInterval(load, 10000);
  document.addEventListener('visibilitychange', onVisible);
});
onUnmounted(() => {
  clearInterval(timer);
  document.removeEventListener('visibilitychange', onVisible);
});
</script>

<template>
  <section v-if="!absent" class="hf" :aria-labelledby="`${k.setting}-h`">
    <h2 :id="`${k.setting}-h`">{{ k.title }}</h2>
    <p class="hint">{{ k.purpose }}{{ others ? `, on this server and the ${others} other member${others === 1 ? '' : 's'} of the cluster` : '' }}.{{ k.after }}</p>

    <p v-if="state" class="state" role="status">
      <template v-if="stored.set">
        <span class="badge flat good">Set</span>
        <span v-if="stored.hint"> ends in <span class="mono">{{ stored.hint }}</span></span>
        <span v-if="stored.account"> · account <strong>{{ stored.account }}</strong></span>
        <span class="when"> · {{ fmtAgo(stored.updated) }}{{ stored.source === 'cluster' ? ', from another member' : '' }}</span>
      </template>
      <template v-else>
        <span class="badge flat">Not set</span>
        <span v-if="stored.updated" class="when"> cleared {{ fmtAgo(stored.updated) }}</span>
      </template>
    </p>
    <p v-if="state?.env" class="hint warn-text">This member uses its own <span class="mono">{{ k.env }}</span> from the environment<span v-if="state.hint"> (ends in <span class="mono">{{ state.hint }}</span>)</span>, which goes before the {{ k.word }} set here{{ others ? '; the other members use the one set here' : '' }}.</p>
    <p v-if="state && !state.downloads" class="hint">This server was built without the hub client: it keeps the {{ k.word }} for the cluster and downloads nothing itself.</p>

    <form @submit.prevent="save">
      <label class="block">{{ stored.set ? 'Replace it' : k.label }}<input v-model="token" class="field" type="password" maxlength="512" :placeholder="k.placeholder" spellcheck="false" autocomplete="off" autocapitalize="off" :disabled="readOnly" /></label>
      <div class="acts">
        <button type="submit" class="primary" :disabled="readOnly || !token.trim() || busy === 'save'">{{ busy === 'save' ? 'Checking…' : 'Save' }}</button>
        <button v-if="stored.set" type="button" class="quiet" :disabled="readOnly || busy === 'clear'" @click="clear">{{ busy === 'clear' ? 'Clearing…' : 'Clear' }}</button>
      </div>
    </form>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-else-if="notice" class="hint" role="status">{{ notice }}</p>
    <p v-if="plain" class="hint warn-text">This page is not on HTTPS: a {{ k.word }} typed here crosses the network unencrypted on its way to the server.</p>
    <p class="hint">{{ k.how }}, then stores it in a file only its user can read; it is never shown again{{ others ? ', and travels between the members only over the cluster’s own encrypted links' : '' }}.</p>
  </section>
</template>

<style scoped>
.state {
  margin: 0.7rem 0 0;
  font-size: 0.92rem;
  overflow-wrap: anywhere;
}
.when {
  color: var(--muted);
}
.badge.flat {
  margin-left: 0;
}
.acts {
  display: flex;
  gap: 0.45rem;
  margin-top: 0.7rem;
}
form {
  margin-top: 0.8rem;
  max-width: 28rem;
}
.hf > .hint {
  max-width: 46rem;
}
.warn-text {
  color: var(--copper);
}
</style>
