<script setup>
import TextActions from './TextActions.vue';
import { writeClipboard } from '../lib/clipboard.js';
import { computed, ref, watch } from 'vue';
import { saveBlob } from '../lib/native.js';

const props = defineProps({ page: { type: Object, required: true }, image: String });
const format = ref('text');
const boxes = ref(true);
const selected = ref(null);
const focus = computed(() => props.page.lines?.[selected.value]);
const text = computed(() => format.value === 'text' ? props.page.text : props.page.layout[format.value]);
const markdown = computed(() => format.value === 'markdown' || props.page.response_format === 'markdown');
const output = ref(null);
const feedback = ref('');
watch(() => props.page, () => {
  feedback.value = '';
  selected.value = null;
  format.value = 'text';
});

async function copy() {
  const body = text.value;
  try {
    await writeClipboard(body);
    feedback.value = 'Copied.';
  } catch {
    output.value?.select();
    feedback.value = 'Text selected. Use the copy command on your device.';
  }
}

function save() {
  const md = markdown.value;
  saveBlob(new Blob([text.value], { type: md ? 'text/markdown' : 'text/plain' }), md ? 'page.md' : 'page.txt');
}

function saveJson() {
  saveBlob(new Blob([JSON.stringify(props.page)], { type: 'application/json' }), 'page.json');
}
</script>

<template>
  <p v-if="page.lines" role="status" class="status">
    {{ page.lines.length ? page.lines.length + (page.lines.length === 1 ? ' line' : ' lines') : 'No text found' }}
    · {{ page.width }} × {{ page.height }}<template v-if="Number.isFinite(page.seconds)"> · {{ page.seconds.toFixed(2) }} s</template>
    <template v-if="page.layout?.tables"> · {{ page.layout.tables.length }} tables</template>
  </p>
  <p v-else-if="!page.text" role="status" class="status">No text found</p>
  <template v-if="page.lines?.length || page.text">
    <label v-if="page.layout" class="inline">Output
      <select v-model="format" @change="feedback = ''">
        <option value="text">Text</option>
        <option value="markdown">Markdown</option>
        <option value="grid_text">Text with columns</option>
      </select>
    </label>
    <textarea ref="output" :value="text" aria-label="Recognized text" readonly :wrap="format === 'grid_text' ? 'off' : 'soft'" dir="auto" class="field mono" rows="8"></textarea>
    <div class="row">
      <button type="button" class="link" @click="copy">Copy</button>
      <button type="button" class="link" @click="save">{{ markdown ? 'Save Markdown' : 'Save text' }}</button>
      <TextActions background :text="text" />
      <button v-if="page.lines" type="button" class="link" @click="saveJson">Save JSON with boxes</button>
      <span class="hint" role="status">{{ feedback }}</span>
    </div>
    <div v-if="page.lines?.length" class="row">
      <label v-if="image" class="inline"><input v-model="boxes" type="checkbox" /> Show line boxes</label>
      <label v-if="boxes" class="inline">Inspect line
        <select v-model="selected">
          <option :value="null">All lines</option>
          <option v-for="(line, i) in page.lines" :key="i" :value="i">{{ i + 1 }} · {{ (line.confidence * 100).toFixed(1) }}%</option>
        </select>
      </label>
    </div>
    <p v-if="boxes && focus" class="hint" role="status">
      {{ focus.script }} · {{ (focus.confidence * 100).toFixed(1) }}% confidence · <bdi>{{ focus.text }}</bdi>
      <template v-if="!image && focus.box"> · Box {{ focus.box.join(', ') }}</template>
    </p>
  </template>
  <svg v-if="image && page.lines" :viewBox="'0 0 ' + page.width + ' ' + page.height" role="img" aria-label="Source image with detected lines">
    <image :href="image" width="100%" height="100%" />
    <g v-if="boxes">
      <polygon v-for="(line, i) in page.lines" :key="i" :points="line.box.join(' ')" vector-effect="non-scaling-stroke"
        :class="{ selected: i === selected }" @click="selected = i === selected ? null : i">
        <title>{{ line.text }}</title>
      </polygon>
    </g>
  </svg>
</template>

<style scoped>
svg { width: 100%; max-height: 56vh; }
polygon { fill: #0285cb18; stroke: #008acb; cursor: pointer; }
polygon:hover, polygon.selected { fill: #ffae1466; stroke: #d05310; stroke-width: 2; }
textarea { resize: vertical; }
.row { margin-top: 0; }
.hint { overflow-wrap: anywhere; }
</style>
