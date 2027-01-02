<script setup>
import { computed, ref, watch } from 'vue';
import { writeClipboard } from '../lib/clipboard.js';
import { saveBlob } from '../lib/native.js';
import TimedTranscript from './TimedTranscript.vue';
import TextActions from './TextActions.vue';

const props = defineProps({
  data: { type: [Object, Array], required: true },
  name: String, player: Object, index: Number, secs: Number, format: String,
  answer: Boolean, languages: Boolean, chooseLanguage: Function,
});
const selected = ref(0);
const batch = computed(() => Array.isArray(props.data));
const position = computed(() => props.index ?? selected.value);
const result = computed(() => batch.value ? props.data[position.value] : props.data);
const stem = computed(() => props.answer ? 'answer' : props.languages ? 'language' : 'transcript');
const name = computed(() => props.name || stem.value + (batch.value ? '-' + (position.value + 1) : ''));
const scores = computed(() => Object.entries(result.value?.emotions || {}).sort((a, b) => b[1] - a[1]));
const display = globalThis.Intl?.DisplayNames ? new Intl.DisplayNames(['en'], { type: 'language', fallback: 'none' }) : null;
function languageName(code) {
  try {
    const label = display?.of(code);
    return label ? label + ' (' + code + ')' : code;
  } catch {
    return code;
  }
}
const stages = { features: 'Features', encode: 'Encoding', prefill: 'Prefill', decode: 'Decoding' };
function saveJson(all = false) {
  const output = all ? stem.value + 's' : name.value.replace(/\.[^.]+$/, '');
  saveBlob(new Blob([JSON.stringify(all ? props.data : result.value)], { type: 'application/json' }), output + '.json');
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
    <button type="button" class="link" @click="saveJson(true)">Download batch (JSON)</button>
  </div>
  <section v-if="languages && result?.languages?.length" :key="position" aria-labelledby="languages-h">
    <h2 id="languages-h">Most likely · {{ languageName(result.language) }}</h2>
    <p class="hint">
      <template v-if="Number.isFinite(result.seconds)">Identified in {{ result.seconds.toFixed(2) }} s · </template>
      <button type="button" class="link" @click="saveJson()">Save language scores (JSON)</button>
    </p>
    <p v-if="chooseLanguage" class="hint">Choose a language to return to Transcribe. {{ batch ? 'It will apply to every recording in this batch.' : 'Review the settings before starting.' }}</p>
    <ol class="plain languages" aria-label="Language probabilities">
      <li v-for="item in result.languages" :key="item.language">
        <div>
          <span>{{ languageName(item.language) }}</span>
          <button v-if="chooseLanguage" type="button" class="link" @click="chooseLanguage(item.language)">Use {{ item.language }}</button>
        </div>
        <meter :aria-label="languageName(item.language)" :value="item.probability" min="0" max="1"></meter>
        <span>{{ (100 * item.probability).toFixed(1) }}%</span>
      </li>
    </ol>
  </section>
  <section v-else-if="typeof result?.text === 'string'" :key="position" aria-labelledby="stt-out-h">
    <h2 id="stt-out-h">{{ answer ? 'Answer' : result.emotions ? 'Top prediction · ' + result.text : 'Text' }}</h2>
    <p class="hint">
      <template v-if="secs != null">{{ secs.toFixed(1) }} s{{ batch ? ' for batch' : '' }} · </template>
      <template v-if="result.duration">{{ result.duration.toFixed(1) }} s of audio · </template>
      <template v-if="result.language">Language {{ result.language }} · </template>
      <button type="button" class="link" @click="copy">{{ result.emotions ? 'Copy label' : 'Copy' }}</button> ·
      <button type="button" class="link" @click="download">{{ result.emotions ? 'Download scores (JSON)' : 'Download' }}</button>
      <template v-if="answer"> · <button type="button" class="link" @click="saveJson()">Save answer and usage (JSON)</button></template>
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
    <template v-if="answer">
      <p v-if="result.finish_reason === 'length'" class="hint" role="status">The answer reached the token limit. Increase maximum new tokens to allow a longer answer.</p>
      <details class="more" v-if="result.usage || result.timings">
        <summary>Tokens and processing time</summary>
        <p v-if="result.usage" class="hint">{{ result.usage.prompt_tokens }} prompt tokens · {{ result.usage.audio_tokens }} audio tokens · {{ result.usage.completion_tokens }} generated · {{ result.usage.total_tokens }} total</p>
        <p v-if="Number.isFinite(result.seconds)" class="hint">{{ result.seconds.toFixed(2) }} s on the server</p>
        <dl class="stages" v-if="result.timings">
          <template v-for="(title, key) in stages" :key="key">
            <template v-if="Number.isFinite(result.timings[key])">
              <dt>{{ title }}</dt><dd>{{ result.timings[key].toFixed(3) }} s</dd>
            </template>
          </template>
        </dl>
      </details>
    </template>
  </section>
  <p v-else class="hint">No result returned for this recording.</p>
</template>

<style scoped>
.stages { display: grid; grid-template-columns: 1fr auto; gap: .25rem; max-width: 24rem; font-variant-numeric: tabular-nums; }
.languages li {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 4rem;
  align-items: center;
  gap: .25rem .5rem;
  margin: .75rem 0;
  font-variant-numeric: tabular-nums;
}
.languages li > div { display: flex; gap: .65rem; flex-wrap: wrap; grid-column: 1 / -1; }
.languages li > span { text-align: right; }
.languages meter { width: 100%; min-width: 0; }
.languages, .scores {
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
