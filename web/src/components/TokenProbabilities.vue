<script setup>
import { computed, ref, watch } from 'vue';
import { saveBlob } from '../lib/native.js';

// Chat returns a list. Raw completions return parallel arrays. Only read
// the current page, even for a long answer with many candidates per token.
const props = defineProps({ scores: { type: [Array, Object], required: true } });
const tokens = computed(() => Array.isArray(props.scores) ? props.scores : props.scores.tokens);
const expanded = ref(false);
const index = ref(0);
watch(() => props.scores, () => { index.value = 0; });
const size = 48;
const start = computed(() => Math.floor(index.value / size) * size);
const end = computed(() => Math.min(start.value + size, tokens.value.length));

function entry(i) {
  const data = props.scores;
  if (Array.isArray(data)) return data[i];
  return {
    token: data.tokens[i],
    logprob: data.token_logprobs[i],
    offset: data.text_offset?.[i],
    top_logprobs: Object.entries(data.top_logprobs?.[i] || {})
      .map(([token, logprob]) => ({ token, logprob }))
      .sort((a, b) => b.logprob - a.logprob),
  };
}
const current = computed(() => entry(index.value));
const page = computed(() => Array.from({ length: end.value - start.value }, (_, n) => entry(start.value + n)));
function spell(token) {
  return token ? token.replaceAll(' ', '·').replaceAll('\n', '↵').replaceAll('\r', '␍').replaceAll('\t', '⇥') : '∅';
}
function probability(value) {
  if (!Number.isFinite(value)) return '—';
  if (value === -9999) return '0%';
  const pct = 100 * Math.exp(value);
  return pct < 0.01 ? '<0.01%' : pct.toFixed(2) + '%';
}
function save() {
  saveBlob(new Blob([JSON.stringify(props.scores)], { type: 'application/json' }), 'token-probabilities.json');
}
</script>

<template>
  <details class="probabilities" @toggle="expanded = $event.target.open">
    <summary>Token probabilities · {{ tokens.length }}</summary>
    <template v-if="expanded">
      <p class="hint">Select a token to inspect its score before sampling or constraints. Spaces appear as · and line breaks as ↵. Only complete visible tokens have scores.</p>
      <div v-if="tokens.length > size" class="pager">
        <button class="link" type="button" :disabled="start === 0" @click="index = start - size">Previous</button>
        <span>{{ start + 1 }}–{{ end }} of {{ tokens.length }}</span>
        <button class="link" type="button" :disabled="end === tokens.length" @click="index = end">Next</button>
      </div>
      <div class="tokens" role="group" aria-label="Scored tokens">
        <button v-for="(t, n) in page" :key="n" type="button" dir="auto" :aria-pressed="index === start + n"
          :aria-label="`Token ${start + n + 1} · ${spell(t.token)} · ${probability(t.logprob)}`"
          :style="{ '--percent': Math.exp(t.logprob) * 100 + '%' }" @click="index = start + n">{{ spell(t.token) }}</button>
      </div>
      <section aria-label="Selected token">
        <p>Token {{ index + 1 }} · <code>{{ JSON.stringify(current.token) }}</code> · <strong>{{ probability(current.logprob) }}</strong></p>
        <p class="hint">
          Log probability {{ current.logprob }}
          <template v-if="current.bytes?.length"> · Bytes {{ current.bytes.join(' ') }}</template>
          <template v-if="current.offset != null"> · Character offset {{ current.offset }}</template>
        </p>
        <table v-if="current.top_logprobs?.length">
          <thead><tr><th>Top candidates</th><th>Probability</th></tr></thead>
          <tbody>
            <tr v-for="(item, k) in current.top_logprobs" :key="k">
              <td><code>{{ JSON.stringify(item.token) }}</code></td>
              <td>{{ probability(item.logprob) }}</td>
            </tr>
          </tbody>
        </table>
      </section>
      <button class="link" type="button" @click="save">Save probabilities JSON</button>
    </template>
  </details>
</template>

<style scoped>
.probabilities { font-size: 0.9rem; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
summary { cursor: pointer; color: var(--verdigris-deep); }
p { margin: 0.4rem 0; }
.pager, .tokens { display: flex; align-items: center; flex-wrap: wrap; gap: 0.45rem; margin: 0.5rem 0; }
.tokens { gap: 0.22rem; }
.tokens button {
  border-radius: 0.2rem;
  border: 1px solid var(--line);
  background: linear-gradient(var(--verdigris), var(--verdigris)) left bottom / var(--percent) 3px no-repeat var(--surface);
  font: 0.83rem/1.2 monospace;
  min-width: 1.65rem;
  max-width: 100%;
  min-height: 2rem;
  padding: 0.28rem 0.26rem 0.38rem;
  overflow-wrap: anywhere;
  cursor: pointer;
}
.tokens button[aria-pressed="true"] { border-color: var(--verdigris-deep); box-shadow: inset 0 0 0 1px var(--verdigris-deep); }
table { border-collapse: collapse; margin-bottom: 0.35rem; width: 100%; max-width: 28rem; }
th, td { text-align: left; padding: 0.25rem 0; border-bottom: 1px solid var(--line); }
th:last-child, td:last-child { text-align: right; padding-left: 0.4rem; }
</style>
