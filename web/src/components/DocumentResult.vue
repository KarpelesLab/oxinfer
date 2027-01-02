<script setup>
import { computed, onBeforeUnmount, ref } from 'vue';
import { boxStyle, readPages, staticDrawing } from '../lib/documents.js';
import { saveBlob } from '../lib/native.js';
import { releaseUrl } from '../lib/files.js';
import CopyText from './CopyText.vue';
import TextActions from './TextActions.vue';

const props = defineProps({ result: { type: Object, required: true }, images: Array, svg: Boolean });
// Results are immutable snapshots mounted once the stream has ended.
// Only the image decoder sees a validated static drawing. Model markup
// and HTML tables are always text, including in a partial reply.
const drawing = props.svg ? staticDrawing(props.result.raw) : null;
const file = drawing?.svg ? new Blob([drawing.svg], { type: 'image/svg+xml' }) : null;
const preview = file ? URL.createObjectURL(file) : '';
onBeforeUnmount(() => releaseUrl(preview));
const pages = props.svg ? [] : readPages(props.result.raw);
const index = ref(0);
const page = computed(() => pages[index.value]);
const image = computed(() => props.images[index.value]);
const boxes = ref(true);
const selected = ref(-1);
const focus = computed(() => page.value?.blocks[selected.value]);
const format = ref(props.svg ? 'raw' : 'page');
const text = computed(() => {
  if (format.value === 'all') return pages.map(p => p.text).join('\n\n');
  if (format.value === 'page') return page.value.text;
  if (format.value === 'block') return focus.value?.text || '';
  return props.result.raw;
});
function choose(i) {
  selected.value = i;
  if (i === -1 && format.value === 'block') format.value = 'page';
}
function save() {
  const name = { raw: 'reply', page: 'page-' + (index.value + 1), block: 'block-' + (selected.value + 1), all: 'document' }[format.value];
  saveBlob(new Blob([text.value], { type: 'text/plain' }), name + '.txt');
}
function saveJson() {
  saveBlob(new Blob([JSON.stringify({ pages })], { type: 'application/json' }), 'document.json');
}
</script>

<template>
  <p class="status" role="status">
    <template v-if="!svg">{{ pages.length }} {{ pages.length === 1 ? 'page' : 'pages' }} · </template>
    <template v-if="result.tokens != null">{{ result.tokens }} tokens · </template>{{ result.seconds.toFixed(2) }} s
  </p>
  <p v-if="result.finish === 'length'" class="hint" role="alert">The reply reached its token limit. Increase Maximum tokens to finish the {{ svg ? 'drawing' : 'document' }}.</p>
  <p v-else-if="result.partial" class="hint" role="alert">The stream stopped early. This reply may be incomplete.</p>
  <template v-if="svg">
    <p v-if="drawing.error" class="hint" role="status">{{ drawing.error }}</p>
    <template v-else>
      <div class="pair">
        <figure><img :src="image.url" alt="Original" referrerpolicy="no-referrer" /><figcaption>Original</figcaption></figure>
        <figure><img :src="preview" alt="Static SVG preview" /><figcaption>SVG</figcaption></figure>
      </div>
      <div><button type="button" class="quiet" @click="saveBlob(file, 'drawing.svg')">Save SVG</button></div>
    </template>
  </template>
  <template v-else>
    <p v-if="pages.length !== images.length" role="alert" class="hint">The page count differs from the input. Check the original reply before using the extracted text.</p>
    <div class="row">
      <label class="inline" v-if="pages.length > 1">Page
        <select v-model="index" @change="choose(-1)">
          <option v-for="(p, i) in pages" :value="i" :key="i">{{ i + 1 }} · {{ p.blocks.length }} blocks</option>
        </select>
      </label>
      <label v-if="page.blocks.length" class="inline">Inspect block
        <select :value="selected" @change="choose(Number($event.target.value))">
          <option value="-1">All blocks</option>
          <option v-for="(b, i) in page.blocks" :key="i" :value="i">{{ i + 1 }} · {{ b.label || 'block' }}</option>
        </select>
      </label>
      <label class="inline">Output
        <select v-model="format">
          <option value="page">Page text</option>
          <option v-if="pages.length > 1" value="all">All pages</option>
          <option v-if="focus" value="block">Block text</option>
          <option value="raw">Original reply</option>
        </select>
      </label>
    </div>
  </template>
  <textarea class="field mono" :aria-label="svg ? 'Original reply' : 'Document text'" :value="text" readonly rows="7" dir="auto"></textarea>
  <div class="row">
    <CopyText :text="text" />
    <button type="button" class="link" @click="save">Save text</button>
    <template v-if="!svg">
      <button type="button" class="link" @click="saveJson">Save blocks as JSON</button>
      <TextActions background :text="text" />
    </template>
  </div>
  <template v-if="!svg">
    <label v-if="image && page.blocks.length" class="inline"><input type="checkbox" v-model="boxes" /> Show block boxes</label>
    <p v-if="focus" class="hint focus" role="status">
      {{ focus.label || 'Block' }}<template v-if="focus.box"> · {{ focus.box.join(', ') }}</template><br />
      <bdi>{{ focus.text }}</bdi>
    </p>
    <figure v-if="image" class="source">
      <img :src="image.url" :alt="'Source page ' + (index + 1)" referrerpolicy="no-referrer" />
      <!-- The Inspect block select provides the keyboard control. -->
      <div v-if="boxes" aria-hidden="true">
        <template v-for="(b, i) in page.blocks" :key="i">
          <span v-if="b.box" :class="{ selected: selected === i }" :style="boxStyle(b.box)" :title="b.label" @click="choose(selected === i ? -1 : i)"></span>
        </template>
      </div>
    </figure>
  </template>
</template>

<style scoped>
.row { margin-top: 0; }
textarea { resize: vertical; }
select, label { min-width: 0; max-width: 100%; }
.focus { overflow-wrap: anywhere; white-space: pre-wrap; }
figure { margin: 0; }
.pair { display: grid; gap: .8rem; grid-template-columns: repeat(auto-fit, minmax(min(14rem, 100%), 1fr)); text-align: center; }
.pair img { width: 100%; height: min(40vh, 22rem); object-fit: contain; background: white; border-radius: .5rem; }
.source { position: relative; width: min(100%, 35rem); justify-self: center; }
.source img { display: block; width: 100%; height: auto; }
.source span { position: absolute; border: 1px solid #008acb; background: #0285cb18; cursor: pointer; }
.source span:hover, .source span.selected { background: #ffae1466; outline: .1rem solid #d05310; }
</style>
