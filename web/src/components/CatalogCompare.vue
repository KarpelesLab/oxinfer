<script setup>
import { computed, onMounted, ref } from 'vue';
import { catalogFit, fmtGb, fmtParams, fmtWeights, recommendedVariant, store } from '../lib/native.js';

const props = defineProps({
  models: Array, first: String, second: String, budget: Number,
  stateOf: Function, labels: Object,
});
const emit = defineEmits(['setup', 'close']);
const dlg = ref(null);
const search = ref('');
// Keep IDs and precision labels. A refreshed catalog can change the
// measurements, the recommendation or even the available versions.
const saved = store.catalogFilters;
const ids = computed(() => new Map(props.models.map(m => [m.model, m])));
function initial(id, fallback) {
  return id && ids.value.has(id.model) ? id : { model: fallback, precision: '' };
}
const pair = ref([
  initial(saved.pair?.[0], props.first),
  initial(saved.pair?.[1], props.second),
]);
const options = computed(() => [...props.models].sort((a, b) =>
  (a.family_name || a.model).localeCompare(b.family_name || b.model) || a.model.localeCompare(b.model)));
const matches = computed(() => {
  const words = search.value.toLowerCase().trim().split(/\s+/);
  return options.value.filter(m => {
    const text = [m.family_name, m.model, m.packaging, m.derivative, ...m.capabilities.map(c => props.labels[c] || c)].join(' ').toLowerCase();
    return words.every(word => text.includes(word));
  });
});
const sides = computed(() => pair.value.map((selection, i) => {
  const m = ids.value.get(selection.model);
  const label = i ? 'B' : 'A';
  if (!m) return { label };
  const v = m.variants.find(v => v.label === selection.precision) || recommendedVariant(m);
  const fit = catalogFit(m, props.budget, v);
  const state = props.stateOf(m);
  const other = ids.value.get(pair.value[1 - i].model);
  const unique = m.capabilities.filter(c => !other?.capabilities.includes(c));
  const speed = !m.capabilities.includes('rerank') && v.decode_tok_s;
  return { m, v, label, fit, state, unique, speed };
}));
const shared = computed(() => sides.value[0].m?.capabilities.filter(c => sides.value[1].m?.capabilities.includes(c)) || []);
const difference = computed(() => {
  const [a, b] = sides.value;
  if (!a.m || !b.m) return '';
  const parts = [];
  if (a.m === b.m) parts.push('Both use the same checkpoint.');
  const [x, y] = [a.v.memory_gb, b.v.memory_gb];
  if (x > 0 && y > 0 && Math.abs(x - y) >= 0.001) {
    parts.push(`${x < y ? 'A' : 'B'} needs about ${fmtGb(Math.abs(x - y))} less memory.`);
  }
  if (a.speed > 0 && b.speed > 0 && a.m.kind === b.m.kind) {
    const ratio = Math.max(a.speed, b.speed) / Math.min(a.speed, b.speed);
    const percent = Math.round((ratio - 1) * 100);
    if (percent) parts.push(`${a.speed > b.speed ? 'A' : 'B'} has an estimated ${percent}% higher decode rate.`);
  }
  return parts.join(' ');
});
function choose(i, model) {
  pair.value[i] = { model, precision: '' };
}
function comparePrecision({ m, v }) {
  pair.value[1] = { model: m.model, precision: m.variants.find(other => other !== v).label };
}
function setup({ m, v }) {
  dlg.value.close();
  emit('setup', m.model, m, v.label);
}
onMounted(() => {
  saved.pair = pair.value;
  dlg.value.showModal();
});
</script>

<template>
  <dialog ref="dlg" aria-labelledby="compare-title" @close="emit('close')">
    <header>
      <h2 id="compare-title">Compare models</h2>
      <button type="button" class="link" @click="dlg.close()">Close</button>
    </header>
    <p class="hint">Compare checkpoints or try two precisions of one model. Fit, memory and speed are estimates for this computer.</p>
    <div class="search">
      <input v-model="search" type="search" class="field" aria-label="Filter comparison choices" placeholder="Filter by model, format or ability" />
      <span class="hint" role="status">{{ matches.length }} matching {{ matches.length === 1 ? 'version' : 'versions' }}</span>
    </div>
    <p v-if="difference" class="summary" role="status">{{ difference }}</p>
    <div class="pair">
      <section v-for="(side, i) of sides" :key="side.label" :aria-label="'Comparison ' + side.label">
        <label class="block">Model {{ side.label }}
          <select class="field" :aria-label="'Model ' + side.label" :value="pair[i].model" @change="choose(i, $event.target.value)">
            <option v-if="!matches.includes(side.m)" :value="pair[i].model">{{ side.m ? side.m.model : 'Choose another version' }}</option>
            <option v-for="model of matches" :key="model.model" :value="model.model">{{ model.model }}</option>
          </select>
        </label>
        <template v-if="side.m">
          <div>
            <strong>{{ side.m.model }}</strong>
            <p class="hint">{{ side.m.packaging }} · {{ fmtParams(side.m.params_b) }} parameters<template v-if="side.m.active_params_b"> · {{ fmtParams(side.m.active_params_b) }} active</template></p>
          </div>
          <div v-if="side.m.variants.length > 1">
            <label :for="'precision-' + side.label">Precision</label>
            <select :id="'precision-' + side.label" class="field" :aria-label="'Precision ' + side.label" :value="side.v.label" @change="pair[i].precision = $event.target.value">
              <option v-for="v of side.m.variants" :key="v.label" :value="v.label">{{ v.label.replace('--quant ', '') }}{{ v.recommended ? ' (recommended)' : '' }}</option>
            </select>
            <button v-if="!i && side.m !== sides[1].m" type="button" class="link" @click="comparePrecision(side)">Compare another precision</button>
          </div>
          <p v-else>{{ side.v.label || side.m.packaging }} · Fixed format</p>
          <div>
            <span :class="['badge', side.fit.cls]">{{ side.fit.text }}</span>
            <span v-if="side.state.text" :class="['badge', side.state.cls]">{{ side.state.text }}</span>
            <p v-if="side.v.runs_on !== 'catalog-only'">{{ side.v.accelerator || side.v.runs_on }}</p>
          </div>
          <dl>
            <dt>Memory</dt><dd>{{ side.v.memory_gb == null ? 'Unknown' : fmtGb(side.v.memory_gb) }}</dd>
            <dt>Decode</dt><dd>{{ side.speed ? '~' + side.speed.toLocaleString('en', { maximumFractionDigits: 1 }) + ' tok/s' : '—' }}</dd>
            <dt>{{ side.m.cached && side.m.checkpoint_bytes != null ? 'On disk' : 'Checkpoint' }}</dt>
            <dd>{{ side.m.cached && side.m.checkpoint_bytes != null ? fmtWeights(side.m.checkpoint_bytes) : fmtGb(side.m.download_gb) }}</dd>
          </dl>
          <div>
            <strong>Only in {{ side.label }}</strong>
            <p>{{ side.unique.map(c => labels[c] || c).join(' · ') || 'None' }}</p>
          </div>
          <div>
            <button v-if="side.m.servable !== false && side.v.runs_on !== 'catalog-only'" type="button" class="quiet"
              @click="setup(side)">Set up {{ side.label }}…</button>
            <p v-else class="hint">{{ side.m.note || 'See catalog details for availability.' }}</p>
          </div>
        </template>
        <p v-else class="hint">This version has left the catalog.</p>
      </section>
    </div>
    <p v-if="shared.length" class="shared"><strong>Both support</strong> {{ shared.map(c => labels[c] || c).join(' · ') }}</p>
  </dialog>
</template>

<style scoped>
dialog { width: min(56rem, calc(100vw - 1rem)); padding: clamp(.75rem, 3vw, 1.5rem); overflow-wrap: anywhere; }
header, .search { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: .25rem 1rem; }
header h2, p, label, dl, dd { margin: 0; }
.search { margin: 1rem 0; }
.search input { margin: 0; flex: 1 1 14rem; min-width: 0; }
.pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .65rem 1rem; }
section { display: grid; grid-template-rows: subgrid; grid-row: span 7; gap: .65rem; min-width: 0; padding: .85rem; background: var(--surface); border: 1px solid var(--line); border-radius: .65rem; }
section > *, select { min-width: 0; max-width: 100%; }
dl { display: grid; grid-template-columns: auto 1fr; gap: .1rem .5rem; padding: .5rem 0; border-block: 1px solid var(--line); }
dt { color: var(--muted); }
dd { text-align: right; font-variant-numeric: tabular-nums; }
.shared { margin-top: .8rem; }
.summary { margin-bottom: .85rem; color: var(--verdigris-deep); }
@media (max-width: 39rem) {
  .pair { grid-template-columns: minmax(0, 1fr); }
  section { grid-template-rows: auto; grid-row: auto; }
}
</style>
