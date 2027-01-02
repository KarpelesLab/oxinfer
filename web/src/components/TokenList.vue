<script setup>
// Keep the table bounded. Tokenize can return over a million IDs, and
// constructing the full text representation is only useful on demand.
import { computed, ref, watch } from 'vue';
import { saveBlob } from '../lib/native.js';
import { writeClipboard } from '../lib/clipboard.js';

const props = defineProps({ data: { type: Object, required: true } });
const emit = defineEmits(['use']);
const first = ref(1);
const last = ref(props.data.tokens.length);
const copied = ref('');
const count = computed(() => props.data.tokens.length);
const valid = computed(() => Number.isInteger(first.value) && Number.isInteger(last.value) &&
  first.value >= 1 && first.value <= last.value && last.value <= count.value);
const size = 24;
const offset = ref(0);
const rows = computed(() => props.data.tokens.slice(offset.value, offset.value + size));
watch(() => props.data, () => {
  first.value = 1;
  last.value = count.value;
  offset.value = 0;
  copied.value = '';
});

function chosen() {
  return props.data.tokens.slice(first.value - 1, last.value).join(', ');
}
async function copy() {
  try {
    await writeClipboard(chosen());
    copied.value = 'IDs copied.';
  } catch {
    copied.value = 'Could not copy. Save the token list instead.';
  }
}
function save() {
  saveBlob(new Blob([JSON.stringify(props.data)], { type: 'application/json' }), 'tokens.json');
}
</script>

<template>
  <section class="tokens" aria-label="Token list">
    <div class="row-actions wrap">
      <h3>Token IDs</h3>
      <button type="button" class="link" @click="save">Save all tokens JSON</button>
    </div>
    <details v-if="count > 1" class="more" @input="copied = ''">
      <summary>Choose a token range · {{ first }}–{{ last }}</summary>
      <div class="row-actions wrap">
        <label>First token <input v-model="first" class="num" type="number" min="1" :max="count" /></label>
        <label>Last token <input v-model="last" class="num" type="number" min="1" :max="count" /></label>
        <button type="button" class="link" @click="first = 1; last = count; copied = ''">All</button>
      </div>
    </details>
    <p v-if="!valid" class="error" role="alert">Choose a range from 1 to {{ count }} in order.</p>
    <div class="row-actions wrap">
      <button type="button" class="quiet" :disabled="!valid" @click="emit('use', 'detokenize', chosen())">Decode these IDs</button>
      <button type="button" class="quiet" :disabled="!valid" @click="emit('use', 'completions', chosen())">Complete these IDs</button>
      <button type="button" class="link" :disabled="!valid" @click="copy">Copy IDs</button>
      <span v-if="copied" class="hint" role="status">{{ copied }}</span>
    </div>
    <p v-if="data.token_strs" class="hint">The server returns vocabulary spellings. A character can span several tokens. Decode the IDs together to recover the text.</p>
    <div v-if="count > size" class="row-actions wrap">
      <button type="button" class="link" :disabled="!offset" @click="offset -= size">Previous</button>
      <span>{{ offset + 1 }}–{{ offset + rows.length }} of {{ count }}</span>
      <button type="button" class="link" :disabled="offset + size >= count" @click="offset += size">Next</button>
      <button type="button" class="link" :disabled="!valid" @click="offset = first - 1 - (first - 1) % size">Go to selection</button>
    </div>
    <table>
      <thead><tr><th>#</th><th>Token ID</th><th v-if="data.token_strs">Vocabulary spelling</th></tr></thead>
      <tbody>
        <tr v-for="(id, i) in rows" :key="i" :class="{ outside: valid && (offset + i + 1 < first || offset + i + 1 > last) }">
          <th scope="row">{{ offset + i + 1 }}</th>
          <td>{{ id }}</td>
          <td v-if="data.token_strs" class="mono">{{ JSON.stringify(data.token_strs[offset + i]) }}</td>
        </tr>
      </tbody>
    </table>
  </section>
</template>

<style scoped>
.tokens { font-variant-numeric: tabular-nums; }
.tokens > * + * { margin: 0.75rem 0 0; }
h3 { margin: 0; font-size: 1rem; }
table { width: 100%; border-collapse: collapse; font-size: .9rem; }
th, td { padding: .28rem .35rem; border-bottom: 1px solid var(--line); text-align: left; }
td:last-child { overflow-wrap: anywhere; white-space: pre-wrap; }
.outside { color: var(--muted); background: var(--surface); }
</style>
