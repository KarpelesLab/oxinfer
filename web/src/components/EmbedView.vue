<script setup>
import SettingsPanel from './SettingsPanel.vue';
// Two native search tools share the same document input and score display.
// Embeddings compare vectors. A reranker reads the query and each document together.
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { allModels, modelsOf, saveBlob, store } from '../lib/native.js';
import { cosine, denseVectors, documentLimit, documentText, documentVectors, packDense, readDocuments, validCount } from '../lib/embeddings.js';
import AudioEmbeddings from './AudioEmbeddings.vue';
import ModelPicker from './ModelPicker.vue';

const props = defineProps({ rerank: Boolean });
const emit = defineEmits(['manage']);
const audio = computed({ get: () => !props.rerank && store.embedAudio, set: (v) => (store.embedAudio = v) });
const kind = computed(() => audio.value ? 'audio_embedding' : props.rerank ? 'rerank' : 'embedding');
const vectorsOnly = ref(false);
const compact = ref(false);
const returnDocs = ref(false);
const format = ref('lines');
const limit = computed(() => documentLimit(props.rerank) + (vectorsOnly.value ? 1 : 0));
const page = ref(0);
const pageSize = 25;
const visible = computed(() => result.value?.ranked.slice(page.value * pageSize, (page.value + 1) * pageSize) || []);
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
  page.value = 0;
  error.value = '';
}
watch([model, audio], () => {
  weights.value = { dense: 1, sparse: 0, colbert: 0 };
  include.value = [];
  reset();
});
onBeforeUnmount(reset);
const parsed = computed(() => {
  try { return { docs: readDocuments(docs.value, format.value, props.rerank) }; }
  catch (e) { return { docs: [], error: e.message }; }
});
const texts = computed(() => parsed.value.docs.map(documentText));
const reading = ref(false);
const reuse = ref(true);
const cache = shallowRef(null);
const canReuse = computed(() => !props.rerank && !audio.value && !vectorsOnly.value && !include.value.length);
const identity = computed(() => {
  const item = allModels().find(m => m.id === model.value);
  return JSON.stringify([model.value, item?.kind, item?.source, item?.options]);
});
function forget() {
  cache.value = null;
  reset();
}
// A status poll replaces the model objects. Compare serving identity, not
// object references. Editing just the query keeps the same document set.
watch(identity, () => { cache.value = null; });
watch([docs, format, vectorsOnly, compact, dimensions, promptName, include, reuse, canReuse], forget, { deep: true });
watch([query, returnDocs], reset);
async function loadFile(event) {
  const file = event.target.files?.[0];
  event.target.value = '';
  if (!file || reading.value) return;
  reset();
  if (file.size > 8 * 1024 * 1024) {
    error.value = 'Choose a document file of 8 MiB or less.';
    return;
  }
  reading.value = true;
  try {
    docs.value = await file.text();
    format.value = /\.jsonl$/i.test(file.name) ? 'jsonl' : /\.json$/i.test(file.name) ? 'json' : 'lines';
  } catch {
    error.value = 'Could not read this file as text.';
  } finally {
    reading.value = false;
  }
}
function preview(input) {
  return Array.isArray(input) ? input.length + ' token IDs · ' + input.slice(0, 8).join(' ') + (input.length > 8 ? ' …' : '') : input;
}
const ready = computed(() => model.value && !working.value && !reading.value && (vectorsOnly.value || query.value.trim())
  && texts.value.length && texts.value.length <= limit.value
  && (!props.rerank || validCount(topN.value))
  && (props.rerank && !embeddingRank.value ? validCount(maxLength.value) : validCount(dimensions.value))
  && (!embeddingRank.value || validWeights.value));

async function run() {
  if (!ready.value) return;
  const documents = texts.value;
  const originals = parsed.value.docs;
  const only = vectorsOnly.value;
  const selected = identity.value;
  const saved = canReuse.value && reuse.value ? cache.value : null;
  const similarity = !props.rerank || embeddingRank.value;
  const hybrid = embeddingRank.value && (weights.value.sparse > 0 || weights.value.colbert > 0);
  reset();
  working.value = new AbortController();
  const { signal } = working.value;
  const t0 = performance.now();
  try {
    let response, ranked, dims, vectors;
    const body = { model: model.value };
    if (similarity && dimensions.value !== '') body.dimensions = dimensions.value;
    if (props.rerank) {
      body.query = query.value.trim();
      body.documents = returnDocs.value ? originals : documents;
      if (returnDocs.value) {
        body.rank_fields = ['text'];
        body.return_documents = true;
      }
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
      body.input = only ? documents : saved ? [query.value.trim()] : [query.value.trim(), ...documents];
      if (compact.value) body.encoding_format = 'base64';
      if (promptName.value.trim()) body.prompt_name = promptName.value.trim();
      if (include.value.length) body.include = [...include.value];
      response = await store.api.post('v1/embeddings', body, { signal });
      if (signal.aborted) return;
      vectors = denseVectors(response, body.input.length);
      dims = vectors[0].length;
      if (saved) {
        if (selected !== identity.value || response.model !== saved.model || dims !== saved.vectors[0].length) {
          cache.value = null;
          throw new Error('The model changed. Run again to refresh the document vectors.');
        }
        vectors.push(...saved.vectors);
        // Keep exports complete and mark the scope of the server's usage.
        response = { ...response, data: [...response.data, ...saved.items],
          oxinfer: { reused_document_vectors: saved.items.length, usage_scope: 'query' } };
      } else if (reuse.value && canReuse.value && selected === identity.value) {
        cache.value = documentVectors(response, vectors);
      }
      ranked = documents.map((text, index) => ({ index, text: preview(text), score: only ? null : cosine(vectors[0], vectors[index + 1]) }));
      if (!only) ranked.sort((a, b) => b.score - a.score);
    }
    if (!signal.aborted) result.value = {
      response, ranked, dims, vectors, similarity, hybrid, only, reused: saved?.items.length, count: documents.length,
      secs: (performance.now() - t0) / 1e3, tokens: response.usage?.total_tokens,
    };
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) working.value = null;
  }
}

function saveDense() {
  const { vectors, dims } = result.value;
  saveBlob(new Blob([packDense(vectors)], { type: 'application/octet-stream' }), `embeddings-${vectors.length}x${dims}.f32`);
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
          <label class="inline"><input type="checkbox" v-model="returnDocs" /> Include documents in ranking JSON</label>
          <p v-if="returnDocs && format !== 'lines'" class="hint">Sends complete records, including metadata, for the server to return with each hit. Only the text field is scored.</p>
          <label class="inline">Top results <input v-model="topN" class="num" type="number" min="1" placeholder="all" /></label>
          <p v-if="!validCount(topN)" class="error" role="alert">Use a positive whole number.</p>
          <p v-else class="hint">Every document is scored. Leave the limit blank to show them all.</p>
        </template>
        <template v-else>
          <label class="block">Prompt name
            <input v-model="promptName" class="field" type="text" placeholder="query, document, … (if the model has them)" spellcheck="false" />
          </label>
          <label class="inline"><input type="checkbox" v-model="compact" /> Pack vectors as float32</label>
          <p v-if="compact" class="hint">Dense and ColBERT vectors travel as base64 in the response and JSON download. The page reads dense vectors for similarity.</p>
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
        <h2>{{ rerank ? 'Rerank documents' : vectorsOnly ? 'Embed documents' : 'Search' }}</h2>
        <label v-if="!rerank" class="inline"><input type="checkbox" v-model="vectorsOnly" /> Embeddings only</label>
        <label v-if="!vectorsOnly" class="block">Query <input v-model="query" class="field wide" type="text" @keydown.enter.prevent="run" /></label>
        <div class="row-actions wrap">
          <label class="block">Input format
            <select class="field" v-model="format" :disabled="reading">
              <option value="lines">One text per line</option>
              <option value="json">JSON array</option>
              <option value="jsonl">JSON Lines</option>
            </select>
          </label>
          <label class="block">Read document file
            <input type="file" accept=".txt,.json,.jsonl" :disabled="reading || !!working" @change="loadFile" />
          </label>
        </div>
        <label class="block">{{ format === 'lines' ? 'Texts, one per line' : 'Documents' }}
          <textarea v-model="docs" :disabled="reading" class="field wide" rows="7" spellcheck="false"></textarea>
        </label>
        <p v-if="format !== 'lines'" class="hint">Use strings or objects with a text field.<template v-if="!rerank"> Each input can also be an array of token IDs.</template>
          <template v-if="!returnDocs"> Extra fields stay in this tab.</template>
        </p>
        <p v-if="parsed.error" class="error" role="alert">{{ parsed.error }}</p>
        <template v-if="canReuse">
          <label class="inline"><input type="checkbox" v-model="reuse" /> Reuse document vectors for new queries</label>
          <div v-if="cache" class="row-actions wrap">
            <span class="hint">{{ cache.items.length }} document vectors in this tab. Only the query will be sent.</span>
            <button type="button" class="link" :disabled="!!working" @click="forget">Forget vectors</button>
          </div>
        </template>
        <div>
          <button type="button" class="primary" :disabled="!ready" @click="run">
            {{ rerank ? (working ? 'Scoring…' : 'Rank by relevance') : (working ? 'Embedding…' : vectorsOnly ? 'Embed documents' : 'Rank by similarity') }}
          </button>
          <button v-if="working" type="button" class="link" @click="reset">Cancel</button>
        </div>
        <p v-if="texts.length > limit" class="error" role="alert">Enter up to {{ limit }} documents. You have {{ texts.length }}.</p>
        <p v-if="!model" class="hint">{{ rerank ? 'Choose a reranker or a text embedding model.' : 'Set up an embedding model first, such as BAAI/bge-small-en-v1.5.' }}</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>

        <section v-if="result" aria-labelledby="emb-out-h">
          <h2 id="emb-out-h">{{ rerank ? 'Most relevant first' : result.only ? 'Embeddings' : 'Closest first' }}</h2>
          <p class="hint" role="status">
            <template v-if="rerank">Showing {{ result.ranked.length }} of {{ result.count }} documents</template>
            <template v-else-if="result.reused">{{ result.dims }} dimensions, {{ result.reused }} document vectors reused, 1 query</template>
            <template v-else>{{ result.dims }} dimensions, {{ result.count + (result.only ? 0 : 1) }} inputs</template>{{ result.tokens ? `, ${result.tokens} tokens` : '' }}
            in {{ result.secs.toFixed(2) }} s. {{ result.only ? 'In input order.' : result.hybrid ? 'Weighted relevance scores can exceed 1.' : result.similarity ? 'Cosine similarity to the query.' : 'Scores range from 0 to 1.' }}
          </p>
          <div class="row-actions wrap">
            <button type="button" class="link" @click="save">{{ rerank ? 'Save ranking JSON' : 'Save embeddings JSON' }}</button>
            <button v-if="result.vectors" type="button" class="link" @click="saveDense">Save dense float32</button>
          </div>
          <p v-if="result.vectors" class="hint">Float32 stores {{ result.vectors.length }} rows × {{ result.dims }} dimensions in little-endian order. {{ result.only ? 'One row per input.' : 'Query first, then documents in input order.' }}</p>
          <div v-if="result.ranked.length > pageSize" class="row-actions wrap">
            <button type="button" class="link" :disabled="!page" @click="page--">Previous</button>
            <span>{{ page * pageSize + 1 }}–{{ page * pageSize + visible.length }} of {{ result.ranked.length }}</span>
            <button type="button" class="link" :disabled="(page + 1) * pageSize >= result.ranked.length" @click="page++">Next</button>
          </div>
          <ol class="plain ranked">
            <li v-for="r in visible" :key="r.index" :class="{ only: result.only }">
              <template v-if="!result.only">
                <span class="score">{{ r.score.toFixed(3) }}</span>
                <span class="meter" aria-hidden="true"><span :style="{ width: `${(((r.score - lo) / (hi - lo)) * 100).toFixed(1)}%` }"></span></span>
              </template>
              <div class="text">
                <span class="hint">#{{ r.index + 1 }} · </span>{{ r.text.length > 300 ? r.text.slice(0, 300) + '…' : r.text }}
                <details v-if="r.text.length > 300" class="more"><summary>Full document</summary><p>{{ r.text }}</p></details>
              </div>
            </li>
          </ol>
        </section>
      </div>
    </section>
  </main>
</template>

<style scoped>
.modes { margin-bottom: 1rem; }
.stack, .block { grid-template-columns: minmax(0, 1fr); }
input[type=file] { min-width: 0; max-width: 100%; }
.ranked li.only { grid-template-columns: 1fr; }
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
.text p { white-space: pre-wrap; }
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
