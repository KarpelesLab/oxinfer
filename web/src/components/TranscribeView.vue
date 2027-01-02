<script setup>
import { readSse } from '../lib/api.js';
import { writeClipboard } from '../lib/clipboard.js';
import SettingsPanel from './SettingsPanel.vue';
import TimedTranscript from './TimedTranscript.vue';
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
const selected = computed(() => modelsOf('transcription').find((m) => m.id === model.value));
const caps = computed(() => selected.value?.capabilities);
const options = computed(() => selected.value?.transcription);
const family = computed(() => options.value?.family);
const cohere = computed(() => family.value === 'cohere-transcribe');
const nemotron = computed(() => family.value === 'nemotron-transcribe');
const classify = computed(() => caps.value?.includes('emotion-recognition'));
const canTranslate = computed(() => !caps.value?.length || caps.value.includes('translation'));
// GigaAM ASR exposes its encoder too. It decodes greedily without a prompt.
const greedy = computed(() => family.value === 'gigaam' || caps.value?.includes('embeddings') && caps.value.includes('speech-to-text'));
const small = computed(() => caps.value?.includes('text-to-speech') && caps.value.includes('speech-to-text'));
const search = computed(() => family.value === 'whisper' || (!family.value && !small.value && !greedy.value));
const modes = computed(() => options.value?.modes || []);
const transcriptMode = ref('');
const context = ref('');
const bestOf = ref('');
const penalty = ref('');
const patience = ref('');
const live = ref('');
const target = ref('');
const selectedTask = ref('transcribe');
const task = computed(() => classify.value ? 'classify' : canTranslate.value ? selectedTask.value : 'transcribe');
const language = ref('');
const format = ref(nemotron.value ? 'text' : 'verbose_json');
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
  live.value = '';
  error.value = '';
}

watch(model, () => {
  selectedTask.value = 'transcribe';
  transcriptMode.value = context.value = bestOf.value = penalty.value = patience.value = '';
});
watch(nemotron, (yes) => { if (yes && format.value !== 'stream') format.value = 'text'; });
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

async function transcriptStream(response, signal) {
  let text, error;
  await readSse(response, (event, data) => {
    if (signal.aborted) return false;
    if (event === 'comment') return;
    const part = JSON.parse(data);
    if (part.error) {
      error = part.error.message || 'Transcription failed.';
      return false;
    }
    if (part.type === 'transcript.text.delta') live.value += part.delta;
    if (part.type === 'transcript.text.done') {
      text = part.text;
      return false;
    }
  });
  if (typeof text !== 'string') throw new Error(error || 'The stream ended before the transcript was complete.');
  return { text };
}

async function run() {
  if (!audio.value || !model.value || recording.value || preparing.value || request.value) return;
  clear();
  request.value = new AbortController();
  const { signal } = request.value;
  const streaming = !classify.value && !small.value && format.value === 'stream';
  const output = classify.value || small.value ? 'verbose_json' : streaming || nemotron.value ? 'text' : format.value;
  const t0 = performance.now();
  try {
    const f = new FormData();
    f.append('model', model.value);
    const { blob, name } = audio.value;
    f.append('response_format', output);
    if (streaming) {
      f.append('stream', 'true');
      if (options.value?.future_context_ms?.includes(context.value)) f.append('future_context_ms', context.value);
    }
    if (!classify.value) {
      if (small.value && task.value === 'translate' && target.value.trim()) f.append('target_language', target.value.trim());
      if (!small.value && !nemotron.value && language.value.trim() && task.value === 'transcribe') f.append('language', language.value.trim());
      if (modes.value.includes(transcriptMode.value)) f.append('transcript_mode', transcriptMode.value);
      if (!greedy.value) {
        if (!cohere.value && prompt.value.trim()) f.append('prompt', prompt.value.trim());
        if (temperature.value) f.append('temperature', String(temperature.value));
        if (search.value) {
          if (!temperature.value && beam.value) {
            f.append('beam_size', beam.value);
            if (patience.value !== '') f.append('patience', patience.value);
          }
          if (bestOf.value !== '') f.append('best_of', bestOf.value);
          if (penalty.value !== '') f.append('length_penalty', penalty.value);
        }
      }
      if (!small.value && output === 'verbose_json') {
        f.append('timestamp_granularities[]', 'segment');
        if (words.value && options.value?.word_timestamps !== false) f.append('timestamp_granularities[]', 'word');
      }
    }
    const path = task.value === 'translate' ? 'translations' : 'transcriptions';
    const id = await store.api.files.input(blob, signal, name);
    if (signal.aborted) return;
    if (id) f.append('file', id);
    else appendMedia(f, 'file', blob, name);
    const r = await store.api.raw(`v1/audio/${path}`, { method: 'POST', body: f, signal });
    const v = streaming ? await transcriptStream(r, signal) : output === 'verbose_json' ? await r.json() : { text: await r.text() };
    if (signal.aborted) return;
    if (classify.value && !v.emotions) throw new Error('The model returned no emotion scores.');
    result.value = { ...v, format: output, secs: (performance.now() - t0) / 1e3 };
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) {
      live.value = '';
      request.value = null;
    }
  }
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
        <label v-if="!small && !nemotron && task === 'transcribe'" class="inline">Language <input v-model="language" class="num" type="text" placeholder="auto" spellcheck="false" aria-describedby="lang-hint" /></label>
        <p v-if="!small && !nemotron && task === 'transcribe'" id="lang-hint" class="hint">{{ greedy ? 'For multilingual v2 use a tag such as ru, en or ru-en.' : 'Use a code such as en, fr or ja.' }} Leave blank for the model’s default.</p>
        <label v-if="!small" class="inline">Output
          <select v-model="format">
            <option v-if="!nemotron" value="verbose_json">Text with timings</option>
            <option value="text">Plain text</option>
            <option value="stream">Show text as it arrives</option>
            <option v-if="!nemotron" value="srt">SRT subtitles</option>
            <option v-if="!nemotron" value="vtt">WebVTT subtitles</option>
          </select>
        </label>
        <p v-if="nemotron" class="hint">Nemotron returns one transcript per file without timestamps. A custom instruction replaces the default task.</p>
        <label v-if="modes.length" class="inline">Transcript mode
          <select v-model="transcriptMode">
            <option value="">Model default</option>
            <option v-for="mode in modes" :key="mode" :value="mode">{{ mode }}</option>
          </select>
        </label>
        <label v-if="format === 'stream' && options?.future_context_ms?.length" class="inline">Lookahead
          <select v-model="context">
            <option value="">Model default</option>
            <option v-for="ms in options.future_context_ms" :key="ms" :value="ms">{{ ms }} ms</option>
          </select>
        </label>
        <p v-if="!small && format === 'stream'" class="hint">Text arrives while the server processes the uploaded file. <template v-if="!nemotron">Choose text with timings for timestamps.</template></p>
        <label v-if="!small && format === 'verbose_json' && options?.word_timestamps !== false" class="inline"><input v-model="words" type="checkbox" /> Word timings</label>
        <template v-if="!greedy">
          <label class="inline">Temperature <input v-model.number="temperature" class="num" type="number" min="0" max="1" step="0.1" /></label>
          <label v-if="search && !temperature" class="inline">Beam size <input v-model.number="beam" class="num" type="number" min="1" max="10" placeholder="1" /></label>
          <details v-if="search" class="more">
            <summary>Decoding options</summary>
            <label v-if="!temperature && beam" class="inline">Beam patience <input v-model="patience" class="num" type="number" min="0.1" step="0.1" placeholder="1" /></label>
            <label class="inline">Best of <input v-model="bestOf" class="num" type="number" min="1" step="1" placeholder="1" /></label>
            <label class="inline">Length penalty <input v-model="penalty" class="num" type="number" min="0" max="1" step="0.1" placeholder="auto" /></label>
            <p class="hint">Beam search applies at zero temperature. Best of ranks samples at higher temperatures, including fallback attempts.</p>
          </details>
          <label v-if="!cohere" class="block">{{ small || nemotron ? 'Instructions' : 'Prompt (names, spelling, style)' }}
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

        <pre v-if="live" class="out" dir="auto">{{ live }}</pre>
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
          <TimedTranscript v-else-if="result.segments?.length" :result="result" :player="player" :name="audio.name" />
          <pre v-else class="out" dir="auto">{{ result.text }}</pre>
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
.rec {
  background: var(--error);
}
</style>
