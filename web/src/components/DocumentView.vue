<script setup>
// Unlimited-OCR-2 and Unlimited-SVG accept image parts of a single user
// message. Use the chat transport without entering the tab's conversation.
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { store, fmtBytes } from '../lib/native.js';
import { mediaUrl, releaseUrl } from '../lib/files.js';
import { HttpChat, fmtStage, repaint } from '../lib/chat.js';
import ModelPicker from './ModelPicker.vue';
import SettingsPanel from './SettingsPanel.vue';
import FileSource from './FileSource.vue';
import DocumentResult from './DocumentResult.vue';

const props = defineProps({ kind: { type: String, required: true } });
const model = defineModel({ required: true });
const emit = defineEmits(['manage', 'busy']);
const svg = props.kind === 'svg';
const pages = shallowRef([]);
const instruction = ref(svg ? 'SVG:' : 'Multi page parsing.');
const temperature = ref(0);
const maxTokens = ref('');
const limit = computed(() => svg ? 30000 : 8000 * Math.max(1, pages.value.length));
const overview = ref(false);
const result = shallowRef(null);
const partial = ref('');
const busy = ref(false);
const stage = ref('');
const error = ref('');
let nextId = 0;
let controller;

function reset() {
  controller?.abort();
  controller = null;
  partial.value = stage.value = error.value = '';
  result.value = null;
  busy.value = false;
}
watch(model, reset);
watch(busy, flag => emit('busy', flag));
onBeforeUnmount(() => {
  reset();
  for (const row of pages.value) releaseUrl(row.url);
  emit('busy', false);
});

function add(files) {
  if (!files.length || busy.value) return;
  reset();
  if (svg) {
    for (const row of pages.value) releaseUrl(row.url);
    pages.value = [];
  }
  const inputs = files.map(file => ({ file, key: nextId++, url: mediaUrl(file) }));
  pages.value = pages.value.concat(inputs);
}
function choose(event) {
  add(Array.from(event.target.files));
  event.target.value = '';
}
function remove(index) {
  reset();
  releaseUrl(pages.value[index].url);
  pages.value = pages.value.filter((_, i) => i !== index);
}
function move(index, offset) {
  reset();
  const ordered = pages.value.slice();
  const [row] = ordered.splice(index, 1);
  ordered.splice(index + offset, 0, row);
  pages.value = ordered;
}

async function run() {
  if (busy.value || !pages.value.length || !model.value) return;
  reset();
  busy.value = true;
  controller = new AbortController();
  const { signal } = controller;
  const api = store.api;
  const chat = new HttpChat(api, model.value);
  const start = performance.now();
  const body = { model: model.value, temperature: temperature.value, max_tokens: maxTokens.value || limit.value };
  const prompt = instruction.value;
  const imageTokens = !svg && overview.value && pages.value.length === 1 ? 273 : undefined;
  let raw = '';
  let response;
  const paint = repaint(() => {
    if (signal === controller?.signal) partial.value = raw.slice(-1200);
  });
  try {
    const images = [];
    for (const { file } of pages.value) {
      stage.value = 'Preparing image ' + (images.length + 1) + ' of ' + pages.value.length + '…';
      const data = await api.files.dataUrl(file, signal);
      signal.throwIfAborted();
      images.push(data.startsWith('file-') ? { kind: 'image', fileId: data } : { kind: 'image', url: data });
    }
    body.messages = [chat.userMessage(prompt, images, { imageTokens })];
    stage.value = svg ? 'Reading the image…' : 'Reading the document…';
    response = await api.chatStream(body, {
      progress: p => { if (!signal.aborted) stage.value = fmtStage(p); },
      delta: ({ content }) => {
        if (signal.aborted || !content) return;
        if (!raw) stage.value = svg ? 'Drawing…' : 'Recognizing text…';
        raw += content;
        paint.request();
      },
    }, signal);
    if (!raw && !signal.aborted) error.value = 'The model returned no text.';
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    paint.flush();
    if (signal === controller?.signal) {
      if (raw) result.value = { raw, tokens: response?.usage?.completion_tokens, finish: response?.finish,
        partial: signal.aborted || !response?.finish, seconds: (performance.now() - start) / 1000 };
      busy.value = false;
      controller = null;
    }
  }
}
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <ModelPicker v-model="model" kind="ocr" title="OCR model" @manage="emit('manage')" />
      <section>
        <h2>{{ svg ? 'Unlimited-SVG' : 'Unlimited-OCR-2' }}</h2>
        <p class="hint">{{ svg ? 'Redraw one image with vector paths and text.' : 'Read a document in page order, including headings, text, tables and their locations.' }}</p>
        <form id="document-settings" @submit.prevent="run">
          <fieldset :disabled="busy">
            <legend class="sr-only">Document settings</legend>
            <label class="block">Instruction
              <textarea v-model="instruction" class="field" rows="2" spellcheck="false"></textarea>
            </label>
            <label class="inline">Maximum tokens
              <input v-model="maxTokens" type="number" class="num" min="1" :placeholder="String(limit)" />
            </label>
            <p class="hint">{{ svg ? 'The default allows 30,000 tokens for the drawing.' : 'The default allows 8,000 tokens per page in one shared budget.' }}</p>
            <label class="inline">Temperature
              <input v-model="temperature" type="number" class="num" min="0" max="2" step="any" required />
            </label>
            <p class="hint">{{ svg ? 'Try 0 for diagrams or 0.5 to 0.8 for photographs.' : 'Use 0 for greedy decoding.' }}</p>
            <template v-if="!svg">
              <label class="inline"><input type="checkbox" v-model="overview" :disabled="pages.length > 1" /> Single page overview only</label>
              <p class="hint" v-if="pages.length > 1">With several pages, the model uses only overviews. Run one page at a time for small print.</p>
              <p class="hint" v-else>Use 273 image tokens to skip extra tiles. This can save time on a large image at the cost of fine detail.</p>
            </template>
          </fieldset>
        </form>
        <p class="hint">Each run sends a new request. Your conversation in Chat stays separate.</p>
      </section>
    </SettingsPanel>
    <section class="pane" :aria-label="svg ? 'Image to SVG' : 'Document OCR'">
      <div class="stack">
        <h2>{{ svg ? 'Redraw an image as SVG' : 'Read a document' }}</h2>
        <label class="block">{{ svg ? 'Image file' : 'Add page images' }}
          <input type="file" :multiple="!svg" accept="image/png,image/jpeg,image/webp,image/gif,image/bmp" :disabled="busy" @change="choose" />
        </label>
        <FileSource v-if="!busy" target="ocr" accept="image" @pick="add([$event])" />
        <p class="hint" v-if="!svg">Add one image per page. Arrange them in reading order before sending.</p>
        <ol class="pages" v-if="pages.length">
          <li v-for="({ key, url, file }, i) in pages" :key="key">
            <img :src="url" :alt="svg ? 'Source image' : 'Page ' + (i + 1)" loading="lazy" referrerpolicy="no-referrer" />
            <div><b>{{ svg ? '' : (i + 1) + '. ' }}</b><bdi>{{ file.name }}</bdi><br /><span class="hint">{{ fmtBytes(file.size) }}</span></div>
            <div class="row">
              <template v-if="pages.length > 1">
                <button type="button" class="link" :disabled="busy || !i" :aria-label="'Move page ' + (i + 1) + ' up'" @click="move(i, -1)">Move up</button>
                <button type="button" class="link" :disabled="busy || i === pages.length - 1" :aria-label="'Move page ' + (i + 1) + ' down'" @click="move(i, 1)">Move down</button>
              </template>
              <button type="button" class="link" :disabled="busy" :aria-label="svg ? 'Remove image' : 'Remove page ' + (i + 1)" @click="remove(i)">Remove</button>
            </div>
          </li>
        </ol>
        <div class="row">
          <button class="primary" type="submit" form="document-settings" :disabled="!model || !pages.length || busy">
            {{ svg ? 'Redraw as SVG' : 'Read document' }}
          </button>
          <button v-if="busy" type="button" class="link" @click="controller?.abort()">Stop</button>
        </div>
        <p v-if="busy" class="status" role="status">{{ stage }}</p>
        <pre v-if="busy && partial" class="tail mono" dir="auto">{{ partial }}</pre>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
        <DocumentResult v-if="result" :result="result" :images="pages" :svg="svg" />
      </div>
    </section>
  </main>
</template>

<style scoped>
fieldset { min-inline-size: 0; padding: 0; margin: 0; border: 0; }
.stack { grid-template-columns: minmax(0, 1fr); }
input[type=file] { max-width: 100%; }
.pages { list-style: none; padding: 0; margin: 0; max-height: 18rem; overflow: auto; }
.pages li { display: grid; grid-template-columns: 3.5rem minmax(0, 1fr) auto; align-items: center; gap: .5rem .8rem;
  overflow-wrap: anywhere; padding: .4rem 0; border-bottom: 1px solid var(--line); }
.pages img { width: 3.5rem; height: 4.25rem; object-fit: contain; }
.pages .row { margin: 0; }
.tail { max-height: 15rem; overflow-wrap: anywhere; white-space: pre-wrap; overflow: auto; }
@media (max-width: 48rem) {
  .pages li { grid-template-columns: 3rem minmax(0, 1fr); }
  .pages .row { grid-column: span 2; }
}
</style>
