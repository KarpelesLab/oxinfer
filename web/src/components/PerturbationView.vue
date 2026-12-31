<script setup>
// A read-only viewer for a saved JSON response. Data stays in the browser.
import { computed, ref, shallowRef } from 'vue';

const source = ref('');
const report = shallowRef(null);
const error = ref('');
const page = ref(0);
const perPage = 50;
const first = computed(() => page.value * perPage);
const visible = computed(() => report.value?.top.slice(first.value, first.value + perPage) || []);
let read = 0;

function reset() {
  ++read;
  page.value = 0;
  report.value = null;
  error.value = '';
}

function display(text) {
  reset();
  try {
    const data = JSON.parse(text);
    if (data?.object !== 'perturbation' || !Array.isArray(data.top)) {
      error.value = 'Choose one perturbation report with a top array.';
      return;
    }
    const invalid = data.top.findIndex((row) => !row || typeof row.gene !== 'string' ||
      ![row.lfc, row.control, row.expression].every(Number.isFinite));
    if (invalid >= 0) {
      error.value = `Row ${invalid + 1} needs a gene label and numeric lfc, control and expression fields.`;
      return;
    }
    report.value = data;
  } catch {
    error.value = 'This report could not be read as JSON.';
  }
}

async function open(event) {
  const [file] = event.target.files;
  if (!file) return;
  event.target.value = '';
  source.value = '';
  reset();
  const id = read;
  try {
    const text = await file.text();
    if (id === read) display(text);
  } catch {
    if (id === read) error.value = `Could not read ${file.name}.`;
  }
}
</script>

<template>
  <main class="layout">
    <aside class="side">
      <section aria-labelledby="report-input">
        <h2 id="report-input">Saved report</h2>
        <p class="hint">Open a CellGemma result here. The file and pasted text stay in this browser tab.</p>
        <label class="block">Open JSON file
          <input type="file" accept=".json,application/json" @change="open" />
        </label>
        <label class="block">Or paste JSON
          <textarea v-model="source" class="field mono" rows="8" spellcheck="false" @input="reset"></textarea>
        </label>
        <button class="primary" :disabled="!source.trim()" @click="display(source)">View report</button>
        <button v-if="report || source || error" class="link" @click="source = ''; reset()">Clear</button>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
      </section>
    </aside>
    <section class="pane" aria-labelledby="report-heading">
      <div class="stack">
        <h2 id="report-heading">Perturbation report</h2>
        <p v-if="!report" class="hint">Open a saved result to see its rows in their original order.</p>
        <template v-else>
          <p class="hint" role="status">
            <template v-if="typeof report.model === 'string'">{{ report.model }} · </template>
            {{ report.top.length }} {{ report.top.length === 1 ? 'row' : 'rows' }}
            <template v-if="Number.isFinite(report.elapsed_seconds)"> · {{ report.elapsed_seconds }} s</template>
            <template v-if="typeof report.finish_reason === 'string'"> · {{ report.finish_reason }}</template>
          </p>
          <div v-if="visible.length" class="rows">
            <table aria-label="Report rows">
              <thead><tr><th scope="col">Gene</th><th scope="col">LFC</th><th scope="col">Expression</th><th scope="col">Control</th></tr></thead>
              <tbody>
                <tr v-for="(row, i) in visible" :key="first + i">
                  <th scope="row">{{ row.gene }}</th>
                  <td>{{ row.lfc }}</td>
                  <td>{{ row.expression }}</td>
                  <td>{{ row.control }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div v-if="report.top.length > perPage" class="row-actions wrap">
            <button class="quiet" :disabled="page === 0" @click="page--">Previous</button>
            <span class="hint" role="status">Rows {{ first + 1 }}–{{ first + visible.length }} of {{ report.top.length }}</span>
            <button class="quiet" :disabled="first + visible.length >= report.top.length" @click="page++">Next</button>
          </div>
        </template>
      </div>
    </section>
  </main>
</template>

<style scoped>
.block, .stack { grid-template-columns: minmax(0, 1fr); }
input { min-width: 0; }
.link { margin-left: 1rem; }
.hint { overflow-wrap: anywhere; }
.rows { overflow-x: auto; }
table { width: 100%; font-variant-numeric: tabular-nums; border-collapse: collapse; }
td, th { text-align: right; padding: 0.4rem 0.6rem; border-bottom: 1px solid var(--line); }
th:first-child { text-align: left; overflow-wrap: anywhere; min-width: 6rem; }
thead { background: var(--surface); }
@media (max-width: 480px) {
  table { font-size: 0.85rem; }
  td, th { padding: 0.4rem 0.25rem; }
  th:first-child { min-width: 4.5rem; }
}
</style>
