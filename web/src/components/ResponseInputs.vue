<script setup>
// Fetch history only on request. Keep one page of displayable fields,
// excluding media payloads, signed links, tool arguments and tool results.
import { onBeforeUnmount, onDeactivated, ref, shallowRef } from 'vue';
import { store } from '../lib/native.js';
import CopyText from './CopyText.vue';

const props = defineProps({ id: { type: String, required: true }, disabled: Boolean });
const emit = defineEmits(['use']);
const expanded = ref(false);
const loading = ref(false);
const failure = ref('');
const rows = shallowRef([]);
const cursors = shallowRef([]);
const next = ref('');
let controller;

function display(item) {
  if (item.type === 'reasoning') return { label: 'Reasoning' };
  if (item.type === 'function_call') return { label: 'Tool call' };
  if (item.type === 'function_call_output') return { label: 'Tool result' };
  if (item.type !== 'message') return { label: 'Other input' };
  const role = { user: 'User', assistant: 'Assistant', system: 'System', developer: 'Developer' };
  const parts = Array.isArray(item.content) ? item.content : [];
  const text = parts.filter(part => ['input_text', 'output_text', 'text'].includes(part.type) && typeof part.text === 'string');
  return {
    label: role[item.role] || 'Message',
    text: text.map(part => part.text).join('\n'),
    omitted: parts.length - text.length,
    reuse: item.role === 'user',
  };
}
async function load(path) {
  if (loading.value) return;
  controller = new AbortController();
  const { signal } = controller;
  const query = new URLSearchParams({ order: 'desc', limit: 10 });
  if (path.length) query.set('after', path.at(-1));
  loading.value = true;
  failure.value = '';
  try {
    const page = await store.api.get(`v1/responses/${props.id}/input_items?` + query, { signal });
    if (signal.aborted) return;
    if (!Array.isArray(page.data) || (page.has_more && (!page.last_id || path.includes(page.last_id)))) {
      throw new Error('The server returned an invalid history page.');
    }
    rows.value = page.data.map(display);
    cursors.value = path;
    next.value = page.has_more ? page.last_id : '';
  } catch (e) {
    if (!signal.aborted) failure.value = e.status === 404 ? 'The stored response is no longer available.' : e.message;
  } finally {
    if (!signal.aborted) loading.value = false;
  }
}
function close() {
  controller?.abort();
  loading.value = expanded.value = false;
  rows.value = cursors.value = [];
  failure.value = next.value = '';
}
function toggle() {
  if (expanded.value) return close();
  expanded.value = true;
  load([]);
}
onBeforeUnmount(close);
onDeactivated(close);
</script>

<template>
  <section class="history" aria-label="Stored inputs">
    <button class="link" type="button" :aria-expanded="expanded" @click="toggle">{{ expanded ? 'Hide saved inputs' : 'View saved inputs' }}</button>
    <template v-if="expanded">
      <p class="hint">Newest first, including earlier turns. Instructions and this reply are separate. Only message text is shown.</p>
      <div v-if="cursors.length || next" class="row-actions wrap">
        <button type="button" class="link" :disabled="!cursors.length || loading" @click="load(cursors.slice(0, -1))">Newer inputs</button>
        <span class="hint">Page {{ cursors.length + 1 }}</span>
        <button type="button" class="link" :disabled="!next || loading" @click="load([...cursors, next])">Older inputs</button>
      </div>
      <span v-if="loading" class="working" role="status">Opening saved inputs…</span>
      <p v-else-if="failure" class="error" role="alert">{{ failure }}
        <button type="button" class="link" @click="load(cursors)">Refresh page</button>
      </p>
      <p v-else-if="!rows.length" class="hint">No saved inputs.</p>
      <ol :key="cursors.length" class="plain">
        <li v-for="(row, i) in rows" :key="i">
          <div class="row-actions wrap">
            <strong>{{ row.label }}</strong>
            <span v-if="row.omitted" class="hint">Other parts omitted · {{ row.omitted }}</span>
            <CopyText v-if="row.text" :text="row.text" label="Copy input text" />
            <button v-if="row.reuse && row.text" type="button" class="link" :disabled="disabled" @click="emit('use', row.text)">Use text as new prompt</button>
          </div>
          <p v-if="row.text" class="message" dir="auto">{{ row.text }}</p>
        </li>
      </ol>
    </template>
  </section>
</template>

<style scoped>
.history { min-width: 0; overflow-wrap: anywhere; }
.row-actions.wrap { align-items: center; gap: .35rem 1rem; }
li { border-top: 1px solid var(--line); padding: .5rem 0; }
.message { white-space: pre-wrap; margin: .2rem 0 0; max-height: 12rem; overflow: auto; }
.hint { margin: .25rem 0; }
</style>
