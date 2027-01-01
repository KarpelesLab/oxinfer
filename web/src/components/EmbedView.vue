<script setup>
import SettingsPanel from './SettingsPanel.vue';
// Two native search tools share the same document input and score display.
// Embeddings compare vectors. A reranker reads the query and each document together.
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { allModels, modelsOf, saveBlob, store } from '../lib/native.js';
import { cosine, documentLimit, validCount } from '../lib/embeddings.js';
import AudioEmbeddings from './AudioEmbeddings.vue';
import ModelPicker from './ModelPicker.vue';

const props = defineProps({ rerank: Boolean });
const emit = defineEmits(['manage']);
const audio = computed({ get: () => !props.rerank && store.embedAudio, set: (v) => (store.embedAudio = v) });
const kind = computed(() => audio.value ? 'audio_embedding' : props.rerank ? 'rerank' : 'embedding');
const limit = documentLimit(props.rerank);
const maxLength = ref('');
const queryPrompt = ref('');
const docPrompt = ref('');
const include = ref([]);
const instruction = ref('');
const topN = ref('');

const model = computed({
  get() {
    const selected = store.chosen[kind.value];
    if (!audio.value || selected) return selected || '';
    // A user key can see an alias without the underlying repository.
    return modelsOf(kind.value).find((m) => m.capabilities?.includes('embeddings') || /gigaam/i.test(m.source || m.id))?.id || '';
  },
  set(v) { store.chosen[kind.value] = v; },
});
const embeddingRank = computed(() => props.rerank && allModels().find((m) => m.id === model.value)?.kind === 'embedding');
const weights = ref({ dense: 1, sparse: 0, colbert: 0 });
const validWeights = computed(() => {
  const values = Object.values(weights.value);
  return values.every((x) => Number.isFinite(x) && x >= 0) && values.some((x) => x > 0);
});
const query = ref('How do I keep my bread fresh?');
const docs = ref(
  [
    'Store bread in a cloth bag at room temperature, or freeze slices for later.',
    'The stock market closed higher on Friday after a week of losses.',
    'A sourdough loaf stays good for three days wrapped in a towel.',
    'Water boils at 100 degrees Celsius at sea level.',
    'Refrigerating bread makes it go stale faster.',
  ].join('\n'),
);
const promptName = ref('');
const dimensions = ref('');
const working = shallowRef(null);
const error = ref('');
const result = shallowRef(null);
function reset() {
  working.value?.abort();
  working.value = null;
  result.value = null;
  error.value = '';
}
watch([model, audio], () => {
  weights.value = { dense: 1, sparse: 0, colbert: 0 };
  include.value = [];
  reset();
});
onBeforeUnmount(reset);
const texts = computed(() => docs.value.split('\n').map((s) => s.trim()).filter(Boolean));
const ready = computed(() => model.value && !working.value && query.value.trim() && texts.value.length && texts.value.length <= limit
  && (!props.rerank || validCount(topN.value))
  && (props.rerank && !embeddingRank.value ? validCount(maxLength.value) : validCount(dimensions.value))
  && (!embeddingRank.value || validWeights.value));

async function run() {
  if (!ready.value) return;
  const documents = texts.value;
  const similarity = !props.rerank || embeddingRank.value;
  const hybrid = embeddingRank.value && (weights.value.sparse > 0 || weights.value.colbert > 0);
  reset();
  working.value = new AbortController();
  const { signal } = working.value;
  const t0 = performance.now();
  try {
    let response, ranked, dims;
    const body = { model: model.value };
    if (similarity && dimensions.value !== '') body.dimensions = dimensions.value;
    if (props.rerank) {
      body.query = query.value.trim();
      body.documents = documents;
      if (embeddingRank.value) {
        body.weights = { ...weights.value };
        if (queryPrompt.value.trim()) body.query_prompt_name = queryPrompt.value.trim();
        if (docPrompt.value.trim()) body.document_prompt_name = docPrompt.value.trim();
      } else {
        if (instruction.value.trim()) body.instruction = instruction.value.trim();
        if (maxLength.value !== '') body.max_length = maxLength.value;
      }
      if (topN.value !== '') body.top_n = topN.value;
      response = await store.api.post('v1/rerank', body, { signal });
      ranked = response.results.map(({ index, relevance_score }) => ({ index, text: documents[index], score: relevance_score }));
    } else {
      body.input = [query.value.trim(), ...documents];
      if (promptName.value.trim()) body.prompt_name = promptName.value.trim();
      if (include.value.length) body.include = [...include.value];
      response = await store.api.post('v1/embeddings', body, { signal });
      const vecs = [...response.data].sort((a, b) => a.index - b.index).map((d) => d.embedding);
      dims = vecs[0].length;
      ranked = documents.map((text, index) => ({ index, text, score: cosine(vecs[0], vecs[index + 1]) })).sort((a, b) => b.score - a.score);
    }
    if (!signal.aborted) result.value = { response, ranked, dims, similarity, hybrid, count: documents.length, secs: (performance.now() - t0) / 1e3, tokens: response.usage?.total_tokens };
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) working.value = null;
  }
}

function save() {
  saveBlob(new Blob([JSON.stringify(result.value.response)], { type: 'application/json' }), props.rerank ? 'ranking.json' : 'embeddings.json');
}

const lo = computed(() => Math.min(0, ...(result.value?.ranked.map((r) => r.score) || [0])));
const hi = computed(() => Math.max(1, ...(result.value?.ranked.map((r) => r.score) || [1])));
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <div v-if="!rerank" class="modes" role="group" aria-label="Embed">
        <button type="button" :aria-pressed="!audio" @click="audio = false">Text</button>
        <button type="button" :aria-pressed="audio" @click="audio = true">Audio</button>
      </div>
      <ModelPicker :key="kind" v-model="model" :kind="kind" :title="audio ? 'GigaAM transcription model' : rerank ? 'Reranker' : 'Embedding model'" @manage="emit('manage')" />
      <section v-if="!audio" aria-labelledby="emb-set-h">
        <h2 id="emb-set-h">Settings</h2>
        <template v-if="rerank">
          <template v-if="embeddingRank">
            <h3>Score weights</h3>
            <p class="hint">Dense compares meaning. BGE-M3 also supports keyword overlap (Sparse) and token matching (ColBERT).</p>
            <label class="inline">Dense <input v-model="weights.dense" class="num" type="number" min="0" step="any" /></label>
            <label class="inline">Sparse <input v-model="weights.sparse" class="num" type="number" min="0" step="any" /></label>
            <label class="inline">ColBERT <input v-model="weights.colbert" class="num" type="number" min="0" step="any" /></label>
            <p v-if="!validWeights" class="error" role="alert">Use nonnegative weights with at least one above zero.</p>
            <p v-else class="hint">Set a weight to zero to skip that score.</p>
            <label class="block">Query prompt name
              <input v-model="queryPrompt" class="field" type="text" placeholder="auto" spellcheck="false" />
            </label>
            <label class="block">Document prompt name
              <input v-model="docPrompt" class="field" type="text" placeholder="auto" spellcheck="false" />
            </label>
          </template>
          <template v-else>
            <label class="block">Instruction
              <textarea v-model="instruction" class="field" rows="3" placeholder="Find passages that answer the query"></textarea>
            </label>
            <label class="inline">Tokens per pair <input v-model="maxLength" class="num" type="number" min="1" placeholder="auto" /></label>
            <p v-if="!validCount(maxLength)" class="error" role="alert">Use a positive whole number.</p>
            <p v-else class="hint">Pairs above the limit fail the request.</p>
          </template>
          <label class="inline">Top results <input v-model="topN" class="num" type="number" min="1" placeholder="all" /></label>
          <p v-if="!validCount(topN)" class="error" role="alert">Use a positive whole number.</p>
          <p v-else class="hint">Every document is scored. Leave the limit blank to show them all.</p>
        </template>
        <template v-else>
          <label class="block">Prompt name
            <input v-model="promptName" class="field" type="text" placeholder="query, document, … (if the model has them)" spellcheck="false" />
          </label>
          <details class="more">
            <summary>Extra outputs for BGE-M3</summary>
            <label class="inline"><input v-model="include" type="checkbox" value="sparse" /> Sparse weights</label>
            <label class="inline"><input v-model="include" type="checkbox" value="colbert" /> ColBERT vectors</label>
            <p class="hint">Included in the JSON download. Similarity here uses dense vectors. ColBERT adds a vector per token and can produce large files.</p>
          </details>
        </template>
        <template v-if="!rerank || embeddingRank">
          <label class="inline">Dimensions <input v-model="dimensions" class="num" type="number" min="1" placeholder="all" /></label>
          <p v-if="!validCount(dimensions)" class="error" role="alert">Use a positive whole number.</p>
          <p v-else class="hint">Fewer dimensions for Matryoshka models (nomic, Qwen3-Embedding, …).</p>
        </template>
      </section>
    </SettingsPanel>

    <AudioEmbeddings v-if="audio" :model="model" />
    <section v-else class="pane" :aria-label="rerank ? 'Reranking' : 'Embeddings'">
      <div class="stack">
        <h2>{{ rerank ? 'Rerank documents' : 'Search' }}</h2>
        <label class="block">Query <input v-model="query" class="field wide" type="text" @keydown.enter.prevent="run" /></label>
        <label class="block">Texts to rank, one per line
          <textarea v-model="docs" class="field wide" rows="7" spellcheck="false"></textarea>
        </label>
        <div>
          <button type="button" class="primary" :disabled="!ready" @click="run">
            {{ rerank ? (working ? 'Scoring…' : 'Rank by relevance') : (working ? 'Embedding…' : 'Rank by similarity') }}
          </button>
          <button v-if="working" type="button" class="link" @click="reset">Cancel</button>
        </div>
        <p v-if="texts.length > limit" class="error" role="alert">Enter up to {{ limit }} documents. You have {{ texts.length }}.</p>
        <p v-if="!model" class="hint">{{ rerank ? 'Choose a reranker or a text embedding model.' : 'Set up an embedding model first, such as BAAI/bge-small-en-v1.5.' }}</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>

        <section v-if="result" aria-labelledby="emb-out-h">
          <h2 id="emb-out-h">{{ rerank ? 'Most relevant first' : 'Closest first' }}</h2>
          <p class="hint" role="status">
            <template v-if="rerank">Showing {{ result.ranked.length }} of {{ result.count }} documents</template>
            <template v-else>{{ result.dims }} dimensions, {{ result.count + 1 }} texts</template>{{ result.tokens ? `, ${result.tokens} tokens` : '' }}
            in {{ result.secs.toFixed(2) }} s. {{ result.hybrid ? 'Weighted relevance scores can exceed 1.' : result.similarity ? 'Cosine similarity to the query.' : 'Scores range from 0 to 1.' }}
          </p>
          <button type="button" class="link" @click="save">{{ rerank ? 'Save ranking JSON' : 'Save embeddings JSON' }}</button>
          <ol class="plain ranked">
            <li v-for="r in result.ranked" :key="r.index">
              <span class="score">{{ r.score.toFixed(3) }}</span>
              <span class="meter" aria-hidden="true"><span :style="{ width: `${(((r.score - lo) / (hi - lo)) * 100).toFixed(1)}%` }"></span></span>
              <span class="text">{{ r.text }}</span>
            </li>
          </ol>
        </section>
      </div>
    </section>
  </main>
</template>

<style scoped>
.modes { margin-bottom: 1rem; }
.wide {
  max-width: 68ch;
}
.ranked li {
  display: grid;
  grid-template-columns: 4.25rem 6rem 1fr;
  gap: 0.75rem;
  align-items: center;
  padding: 0.35rem 0;
  border-bottom: 1px solid var(--line);
  max-width: 72ch;
}
.text {
  overflow-wrap: anywhere;
}
.score {
  font-variant-numeric: tabular-nums;
  font-size: 0.9rem;
}
.meter {
  height: 6px;
  background: var(--line);
  border-radius: 3px;
  overflow: hidden;
}
.meter span {
  display: block;
  height: 100%;
  background: var(--verdigris);
}
@media (max-width: 520px) {
  .ranked li {
    grid-template-columns: 4.25rem 1fr;
  }
  .meter {
    display: none;
  }
}
</style>
