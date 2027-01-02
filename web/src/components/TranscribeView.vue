<script setup>
import { writeClipboard } from '../lib/clipboard.js';
import SettingsPanel from './SettingsPanel.vue';
import TextActions from './TextActions.vue';
import FileSource from './FileSource.vue';
import { appendMedia, mediaUrl, releaseUrl } from '../lib/files.js';
// Transcription, translation and GigaAM emotion classification share the audio upload.
import { computed, onDeactivated, onUnmounted, ref, shallowRef, watch } from 'vue';
import { modelsOf, store } from '../lib/native.js';
import { useRecorder } from '../lib/recorder.js';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage', 'busy']);

const model = computed({ get: () => store.chosen.transcription || '', set: (v) => (store.chosen.transcription = v) });
// A user key may only see a public alias. Read the selected checkpoint's
// capabilities, including those announced by another cluster member.
const caps = computed(() => modelsOf('transcription').find((m) => m.id === model.value)?.capabilities);
const classify = computed(() => caps.value?.includes('emotion-recognition'));
const canTranslate = computed(() => !caps.value?.length || caps.value.includes('translation'));
// GigaAM ASR exposes its encoder too. It decodes greedily without a prompt.
const greedy = computed(() => caps.value?.includes('embeddings') && caps.value.includes('speech-to-text'));
const small = computed(() => caps.value?.includes('text-to-speech') && caps.value.includes('speech-to-text'));
const target = ref('');
const selectedTask = ref('transcribe');
const task = computed(() => classify.value ? 'classify' : canTranslate.value ? selectedTask.value : 'transcribe');
const language = ref('');
const format = ref('verbose_json');
const words = ref(false);
const prompt = ref('');
const temperature = ref(0);
const beam = ref('');
const audio = ref(null); // { blob, url, name }
const request = shallowRef(null);
const player = ref(null);
onDeactivated(() => player.value?.pause());
watch(request, (value) => emit('busy', !!value));
const error = ref('');
const result = shallowRef(null);
const scores = computed(() => Object.entries(result.value?.emotions || {}).sort((a, b) => b[1] - a[1]));

function clear() {
  request.value?.abort();
  request.value = null;
  result.value = null;
  error.value = '';
}

watch(model, () => { selectedTask.value = 'transcribe'; });
watch([model, task, audio], clear);

function pickFile(e) {
  const f = e.target.files?.[0];
  if (!f) return;
  setAudio(f, f.name);
  e.target.value = '';
}

function setAudio(blob, name) {
  cancel();
  if (audio.value) releaseUrl(audio.value.url);
  audio.value = { blob, name, url: mediaUrl(blob) };
}

const { recording, preparing, recSecs, record, stopRecording, cancel } = useRecorder(error, (blob) =>
  setAudio(blob, `recording-${new Date().toISOString().slice(11, 19).replace(/:/g, '')}.wav`));

async function run() {
  if (!audio.value || !model.value || recording.value || preparing.value || request.value) return;
  clear();
  request.value = new AbortController();
  const { signal } = request.value;
  const output = classify.value || small.value ? 'verbose_json' : format.value;
  const t0 = performance.now();
  try {
    const f = new FormData();
    f.append('model', model.value);
    appendMedia(f, 'file', audio.value.blob, audio.value.name);
    f.append('response_format', output);
    if (!classify.value) {
      if (small.value && task.value === 'translate' && target.value.trim()) f.append('target_language', target.value.trim());
      if (!small.value && language.value.trim() && task.value === 'transcribe') f.append('language', language.value.trim());
      if (!greedy.value) {
        if (prompt.value.trim()) f.append('prompt', prompt.value.trim());
        if (temperature.value) f.append('temperature', String(temperature.value));
        if (!small.value && beam.value) f.append('beam_size', String(beam.value));
      }
      if (!small.value && output === 'verbose_json') {
        f.append('timestamp_granularities[]', 'segment');
        if (words.value) f.append('timestamp_granularities[]', 'word');
      }
    }
    const path = task.value === 'translate' ? 'translations' : 'transcriptions';
    const r = await store.api.raw(`v1/audio/${path}`, { method: 'POST', body: f, signal });
    const v = output === 'verbose_json' ? await r.json() : { text: await r.text() };
    if (signal.aborted) return;
    if (classify.value && !v.emotions) throw new Error('The model returned no emotion scores.');
    result.value = { ...v, format: output, secs: (performance.now() - t0) / 1e3 };
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) request.value = null;
  }
}

function ts(t) {
  const m = Math.floor(t / 60);
  return `${m}:${(t - m * 60).toFixed(1).padStart(4, '0')}`;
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
  const { text, emotions, duration, format } = result.value;
  const ext = emotions ? 'emotions.json' : { srt: 'srt', vtt: 'vtt' }[format] || 'txt';
  const data = emotions ? JSON.stringify({ text, emotions, duration }, null, 2) : text;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([data], { type: emotions ? 'application/json' : 'text/plain' }));
  a.download = `${(audio.value?.name || 'transcript').replace(/\.[^.]+$/, '')}.${ext}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

onUnmounted(() => {
  clear();
  if (audio.value) releaseUrl(audio.value.url);
});
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <ModelPicker v-model="model" kind="transcription" title="Speech or emotion model" @manage="emit('manage')" />
      <section v-if="classify" aria-labelledby="emo-set-h">
        <h2 id="emo-set-h">Emotion recognition</h2>
        <p class="hint">The model scores the tone of the whole recording. A score describes the sound of the voice and may differ from how the speaker feels.</p>
      </section>
      <section v-else aria-labelledby="stt-set-h">
        <h2 id="stt-set-h">Settings</h2>
        <label v-if="canTranslate" class="inline">Task
          <select v-model="selectedTask">
            <option value="transcribe">Write down what is said</option>
            <option value="translate">{{ small ? 'Translate speech' : 'Translate it to English' }}</option>
          </select>
        </label>
        <p v-if="small" class="hint">The model detects the input language. Recordings can be up to five minutes. Results have no timestamps.</p>
        <label v-if="small && task === 'translate'" class="inline">Target language
          <input v-model="target" class="field" type="text" placeholder="English" />
        </label>
        <label v-if="!small && task === 'transcribe'" class="inline">Language <input v-model="language" class="num" type="text" placeholder="auto" spellcheck="false" aria-describedby="lang-hint" /></label>
        <p v-if="!small && task === 'transcribe'" id="lang-hint" class="hint">{{ greedy ? 'For multilingual v2 use a tag such as ru, en or ru-en.' : 'Use a code such as en, fr or ja.' }} Leave blank for the model’s default.</p>
        <label v-if="!small" class="inline">Output
          <select v-model="format">
            <option value="verbose_json">Text with timings</option>
            <option value="text">Plain text</option>
            <option value="srt">SRT subtitles</option>
            <option value="vtt">WebVTT subtitles</option>
          </select>
        </label>
        <label v-if="!small && format === 'verbose_json'" class="inline"><input v-model="words" type="checkbox" /> Word timings</label>
        <template v-if="!greedy">
          <label class="inline">Temperature <input v-model.number="temperature" class="num" type="number" min="0" max="1" step="0.1" /></label>
          <label v-if="!small" class="inline">Beam size <input v-model.number="beam" class="num" type="number" min="1" max="10" placeholder="1" /></label>
          <label class="block">{{ small ? 'Instructions' : 'Prompt (names, spelling, style)' }}
            <input v-model="prompt" class="field" type="text" spellcheck="false" />
          </label>
        </template>
      </section>
    </SettingsPanel>

    <section class="pane" :aria-label="classify ? 'Emotion recognition' : 'Speech to text'">
      <div class="stack">
        <h2>Audio</h2>
        <div class="row-actions wrap">
          <label class="quiet as-button">Choose a file…<input class="sr-only" type="file" accept="audio/*,video/*" @change="pickFile" /></label>
          <FileSource target="transcription" accept="audio,video" @pick="setAudio($event, $event.name)" />
          <template v-if="preparing">
            <span role="status" class="hint">{{ preparing }}</span>
            <button type="button" class="link" @click="cancel">Cancel recording</button>
          </template>
          <button v-else-if="!recording" type="button" class="quiet" @click="record">Record</button>
          <button v-else type="button" class="primary rec" @click="stopRecording">Stop recording ({{ recSecs.toFixed(0) }} s)</button>
        </div>
        <p v-if="!audio && !recording" class="empty">Choose an audio or video file, or record from the microphone.</p>
        <template v-if="audio">
          <p class="hint">{{ audio.name }}</p>
          <audio ref="player" :src="audio.url" controls class="player"></audio>
        </template>
        <div>
          <button v-if="request" type="button" class="quiet" @click="clear">Cancel</button>
          <button v-else type="button" class="primary" :disabled="!audio || !model || !!recording || !!preparing" @click="run">{{ classify ? 'Classify emotion' : task === 'translate' ? 'Translate' : 'Transcribe' }}</button>
        </div>
        <p v-if="!model" class="hint">Choose a speech model such as openai/whisper-small or an emotion model such as gigaam:emo.</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
        <p v-if="request" class="working" role="status">Listening… long recordings take a while.</p>

        <section v-if="result" aria-labelledby="stt-out-h">
          <h2 id="stt-out-h">{{ result.emotions ? 'Top prediction · ' + result.text : 'Text' }}</h2>
          <p class="hint">
            {{ result.secs.toFixed(1) }} s<template v-if="result.duration"> for {{ result.duration.toFixed(1) }} s of audio</template><template v-if="result.language">, language {{ result.language }}</template>.
            <button type="button" class="link" @click="copy">{{ result.emotions ? 'Copy label' : 'Copy' }}</button> ·
            <button type="button" class="link" @click="download">{{ result.emotions ? 'Download scores (JSON)' : 'Download' }}</button>
          </p>
          <div v-if="!result.emotions && result.text" class="row-actions wrap">
            <TextActions :text="result.text" />
          </div>
          <p v-if="copyStatus" role="status" class="hint">{{ copyStatus }}</p>
          <ol v-if="result.emotions" class="scores plain" aria-label="Emotion probabilities">
            <li v-for="[label, probability] in scores" :key="label">
              <span>{{ label }}</span>
              <meter :aria-label="label" :value="probability" min="0" max="1"></meter>
              <span>{{ (100 * probability).toFixed(1) }}%</span>
            </li>
          </ol>
          <ol v-else-if="result.segments?.length" class="segments">
            <li v-for="(s, i) in result.segments" :key="i">
              <span class="t">{{ ts(s.start) }}–{{ ts(s.end) }}</span>
              <span>{{ s.text.trim() }}</span>
            </li>
          </ol>
          <pre v-else class="out">{{ result.text }}</pre>
          <details v-if="result.words?.length" class="more">
            <summary>Words ({{ result.words.length }})</summary>
            <p class="words"><span v-for="(w, i) in result.words" :key="i" :title="`${ts(w.start)}–${ts(w.end)}`">{{ w.word }} </span></p>
          </details>
        </section>
      </div>
    </section>
  </main>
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
.segments {
  margin: 0.5rem 0 0;
  padding: 0;
  list-style: none;
  max-width: 72ch;
}
.segments li {
  display: grid;
  grid-template-columns: 7.5rem 1fr;
  gap: 0.75rem;
  padding: 0.25rem 0;
  border-bottom: 1px solid var(--line);
}
.t {
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  font-size: 0.88rem;
}
.rec {
  background: var(--error);
}
.words {
  max-width: 72ch;
}
</style>
