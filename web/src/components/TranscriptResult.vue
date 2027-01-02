<script setup>
import { computed, ref, watch } from 'vue';
import { writeClipboard } from '../lib/clipboard.js';
import { saveBlob } from '../lib/native.js';
import TimedTranscript from './TimedTranscript.vue';
import TextActions from './TextActions.vue';

const props = defineProps({
  data: { type: [Object, Array], required: true },
  name: String, player: Object, index: Number, secs: Number, format: String,
});
const selected = ref(0);
const batch = computed(() => Array.isArray(props.data));
const position = computed(() => props.index ?? selected.value);
const result = computed(() => batch.value ? props.data[position.value] : props.data);
const name = computed(() => props.name || (batch.value ? 'transcript-' + (position.value + 1) : 'transcript'));
const scores = computed(() => Object.entries(result.value?.emotions || {}).sort((a, b) => b[1] - a[1]));
function saveAll() {
  saveBlob(new Blob([JSON.stringify(props.data)], { type: 'application/json' }), 'transcripts.json');
}

const copyStatus = ref('');
watch(result, () => { copyStatus.value = ''; });
async function copy() {
  const source = result.value;
  try {
    await writeClipboard(source.text);
    if (source === result.value) copyStatus.value = 'Copied.';
  } catch {
    if (source === result.value) copyStatus.value = 'Select the text to copy it manually.';
  }
}

function download() {
  const { text, emotions, duration } = result.value;
  const format = result.value.response_format || props.format;
  const ext = emotions ? 'emotions.json' : { srt: 'srt', vtt: 'vtt' }[format] || 'txt';
  const data = emotions ? JSON.stringify({ text, emotions, duration }, null, 2) : text;
  saveBlob(new Blob([data], { type: emotions ? 'application/json' : 'text/plain' }), name.value.replace(/\.[^.]+$/, '') + '.' + ext);
}

</script>

<template>
  <div v-if="batch" class="row-actions wrap">
    <label v-if="index == null" class="inline">Recording in batch
      <select v-model="selected" aria-label="Recording in batch">
        <option v-for="(_, i) in data" :key="i" :value="i">{{ i + 1 }} of {{ data.length }}</option>
      </select>
    </label>
    <button type="button" class="link" @click="saveAll">Download batch (JSON)</button>
  </div>
  <section v-if="typeof result?.text === 'string'" :key="position" aria-labelledby="stt-out-h">
    <h2 id="stt-out-h">{{ result.emotions ? 'Top prediction · ' + result.text : 'Text' }}</h2>
    <p class="hint">
      <template v-if="secs != null">{{ secs.toFixed(1) }} s{{ batch ? ' for batch' : '' }} · </template>
      <template v-if="result.duration">{{ result.duration.toFixed(1) }} s of audio · </template>
      <template v-if="result.language">Language {{ result.language }} · </template>
      <button type="button" class="link" @click="copy">{{ result.emotions ? 'Copy label' : 'Copy' }}</button> ·
      <button type="button" class="link" @click="download">{{ result.emotions ? 'Download scores (JSON)' : 'Download' }}</button>
    </p>
    <div v-if="!result.emotions && result.text" class="row-actions wrap">
      <TextActions background :text="result.text" />
    </div>
    <p v-if="copyStatus" role="status" class="hint">{{ copyStatus }}</p>
    <ol v-if="result.emotions" class="scores plain" aria-label="Emotion probabilities">
      <li v-for="[label, probability] in scores" :key="label">
        <span>{{ label }}</span>
        <meter :aria-label="label" :value="probability" min="0" max="1"></meter>
        <span>{{ (100 * probability).toFixed(1) }}%</span>
      </li>
    </ol>
    <TimedTranscript v-else-if="result.segments?.length" :result="result" :player="player" :name="name" />
    <pre v-else class="out" dir="auto">{{ result.text }}</pre>
  </section>
  <p v-else class="hint">No transcript returned for this recording.</p>
</template>

<style scoped>
.scores {
  max-width: 32rem;
}
.scores li {
  display: grid;
  grid-template-columns: 1fr 2fr 4rem;
  align-items: center;
  gap: 0.5rem;
  overflow-wrap: anywhere;
  margin-top: 0.4rem;
}
.scores meter {
  width: 100%;
  min-width: 0;
}
.scores li span:last-child {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
</style>
