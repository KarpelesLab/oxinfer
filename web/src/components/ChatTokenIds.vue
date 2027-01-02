<script setup>
import { computed, inject, ref, watch } from 'vue';
import TokenList from './TokenList.vue';

const props = defineProps({ rounds: { type: Array, required: true }, model: String });
const openIds = inject('openIds');
const expanded = ref(false);
const step = ref(props.rounds.length - 1);
const part = ref('reply');
const current = computed(() => props.rounds[step.value]);
const data = computed(() => ({
  model: props.model, round: step.value + 1, part: part.value, tokens: current.value?.[part.value],
}));
watch(() => props.rounds, () => {
  step.value = props.rounds.length - 1;
  part.value = 'reply';
});
</script>

<template>
  <details v-if="current" class="token-ids" @toggle="expanded = $event.target.open">
    <summary>Token IDs · {{ current.prompt.length }} prompt · {{ current.reply.length }} reply</summary>
    <template v-if="expanded">
      <p class="hint">IDs can include system instructions, reasoning and tool calls. Images use placeholders. Keep exports private.</p>
      <div class="row-actions wrap">
        <label v-if="rounds.length > 1">Request
          <select v-model="step">
            <option v-for="(_, index) in rounds" :key="index" :value="index">{{ index + 1 }} of {{ rounds.length }}</option>
          </select>
        </label>
        <div class="modes" role="group" aria-label="Token sequence">
          <button v-for="kind in ['prompt', 'reply']" :key="kind" type="button" :aria-pressed="part === kind" @click="part = kind">
            {{ kind === 'prompt' ? 'Prompt' : 'Reply' }}
          </button>
        </div>
      </div>
      <TokenList v-if="data.tokens.length" :data="data" @use="(action, ids) => openIds(model, action, ids)" />
      <p v-else class="hint">No IDs in this sequence.</p>
    </template>
  </details>
  <p v-else class="hint">The server did not return token IDs.</p>
</template>

<style scoped>
.token-ids { font-size: .9rem; font-variant-numeric: tabular-nums; }
summary { cursor: pointer; color: var(--verdigris-deep); }
.token-ids > * + * { margin: .6rem 0 0; }
</style>
