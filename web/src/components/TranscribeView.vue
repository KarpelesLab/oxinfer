<script setup>
import { readSse } from '../lib/api.js';
import MediaJobOption from './MediaJobOption.vue';
import TextJobResult from './TextJobResult.vue';
import TranscriptionDecoding from './TranscriptionDecoding.vue';
import SettingsPanel from './SettingsPanel.vue';
import FileSource from './FileSource.vue';
import WavSection from './WavSection.vue';
import { mediaUrl, releaseUrl } from '../lib/files.js';
// Spoken-language identification, audio questions and transcription
// share recording selection, batch handling and background jobs.
import { computed, onDeactivated, onUnmounted, ref, shallowRef, watch } from 'vue';
import { modelsOf, store } from '../lib/native.js';
import { useRecorder } from '../lib/recorder.js';
import { appendRecordings, decodingDefaults, decodingOptions } from '../lib/transcription.js';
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
const canDetect = computed(() => options.value?.language_detection ?? caps.value?.includes('language-detection'));
const canAnswer = computed(() => options.value?.audio_question_answering ?? caps.value?.includes('audio-question-answering'));
// GigaAM ASR exposes its encoder too. It decodes greedily without a prompt.
const greedy = computed(() => family.value === 'gigaam' || caps.value?.includes('embeddings') && caps.value.includes('speech-to-text'));
const small = computed(() => caps.value?.includes('text-to-speech') && caps.value.includes('speech-to-text'));
const search = computed(() => family.value === 'whisper' || (!family.value && !small.value && !greedy.value));
const whisper = computed(() => family.value === 'whisper');
const modes = computed(() => options.value?.modes || []);
const transcriptMode = ref('');
const context = ref('');
const live = ref('');
const target = ref('');
const selectedTask = ref('transcribe');
const task = computed({
  get() {
    if (classify.value) return 'classify';
    if (selectedTask.value === 'translate' && canTranslate.value) return 'translate';
    if (selectedTask.value === 'languages' && canDetect.value) return 'languages';
    if (selectedTask.value === 'answers' && canAnswer.value) return 'answers';
    return 'transcribe';
  },
  set: v => { selectedTask.value = v; },
});
const detecting = computed(() => task.value === 'languages');
const answering = computed(() => task.value === 'answers');
const actions = { transcribe: 'Transcribe', translate: 'Translate', classify: 'Classify emotion', answers: 'Ask question', languages: 'Identify language' };
const matches = ref(5);
const question = ref('');
const system = ref('');
const think = ref(false);
const chunk = ref('');
const language = ref('');
const identified = ref('');
function useLanguage(code) {
  language.value = identified.value = code;
  task.value = 'transcribe';
}
watch(language, code => { if (code !== identified.value) identified.value = ''; });
const format = ref('verbose_json');
const displayFormat = computed({
  get: () => nemotron.value && format.value !== 'stream' ? 'text' : format.value,
  set: value => { format.value = value; },
});
const words = ref(false);
const prompt = ref('');
const decoding = ref(decodingDefaults());
const input = shallowRef(null);
const selection = shallowRef(null);
const recordings = shallowRef([]);
const multiple = computed(() => recordings.value.length > 1);
const compact = ref(false);
const controls = computed(() => ({
  search: search.value && !answering.value, whisper: whisper.value, small: small.value, multiple: multiple.value,
  cohere: cohere.value, nemotron: nemotron.value || answering.value,
  seedable: whisper.value || small.value || cohere.value || nemotron.value || answering.value,
}));
const settings = computed(() => classify.value || greedy.value || detecting.value ? { options: {} } : decodingOptions(decoding.value, controls.value));
const index = ref(0);
const audio = computed(() => recordings.value[index.value]);
const background = ref(null);
const endpoint = computed(() => 'v1/audio/' + (detecting.value || answering.value ? task.value :
  task.value === 'translate' ? 'translations' : 'transcriptions'));
const streaming = computed(() => !multiple.value && !classify.value && !small.value && !detecting.value && !answering.value && format.value === 'stream');
const output = computed(() => {
  if (detecting.value || answering.value) return 'json';
  if (multiple.value) return nemotron.value || (compact.value && !classify.value && !small.value) ? 'json' : 'verbose_json';
  if (classify.value || small.value) return 'verbose_json';
  return streaming.value || nemotron.value ? 'text' : format.value;
});
const request = shallowRef(null);
const player = ref(null);
onDeactivated(() => player.value?.pause());
watch(request, value => emit('busy', !!value));
const error = ref('');
const result = shallowRef(null);
const issue = computed(() => {
  if (settings.value.error) return settings.value.error;
  if (detecting.value && (!Number.isInteger(matches.value) || matches.value < 1 || matches.value > 100)) return 'Choose 1 to 100 languages to show.';
  if (answering.value && chunk.value !== '' && (!Number.isInteger(chunk.value) || chunk.value < 1 || chunk.value > 1024)) {
    return 'Choose a prefill chunk size of 1 to 1024 tokens.';
  }
  if (small.value && selection.value?.duration > 300) return 'Choose up to five minutes for this model.';
  return '';
});
const ready = computed(() => audio.value && model.value && !issue.value && !recording.value && !preparing.value && !request.value &&
  (!answering.value || question.value.trim()) && background.value?.ready !== false);
watch(() => background.value?.enabled, enabled => {
  if (enabled && format.value === 'stream') format.value = 'verbose_json';
});

function clear() {
  background.value?.detach();
  request.value?.abort();
  request.value = null;
  result.value = null;
  live.value = '';
  error.value = '';
}

watch(model, () => {
  selectedTask.value = 'transcribe';
  if (identified.value) language.value = identified.value = '';
  question.value = system.value = chunk.value = '';
  think.value = false;
  transcriptMode.value = context.value = '';
  decoding.value = decodingDefaults();
});
watch([model, task, recordings], clear);
watch(recordings, () => {
  if (identified.value) language.value = identified.value = '';
});

function pickFile(e) {
  const files = [...e.target.files];
  if (!files.length) return;
  setRecordings(files.map(blob => ({ blob, name: blob.name })));
  e.target.value = '';
}

function setRecordings(items) {
  cancel();
  // Keep the original apart from the uploaded selection. A batch uses
  // its existing order and a single range always starts at time zero.
  if (items.length === 1 && input.value === items[0].blob) return;
  selection.value = null;
  input.value = items.length === 1 ? items[0].blob : null;
  show(input.value ? [] : items);
}
function selectRange(value) {
  selection.value = value;
  show(value?.file ? [{ blob: value.file, name: value.file.name }] : []);
}
function show(items) {
  index.value = 0;
  for (const item of recordings.value) releaseUrl(item.url);
  recordings.value = items.map(item => ({ ...item, url: mediaUrl(item.blob) }));
}
function setAudio(blob, name) {
  setRecordings([{ blob: blob.name ? blob : new File([blob], name, { type: blob.type }), name }]);
}
function receiveClips(files) {
  if ((input.value || recordings.value.length) && !window.confirm('Replace the current recordings and results with the speech clips?')) return;
  if (answering.value || detecting.value) task.value = 'transcribe';
  setRecordings(files.map(blob => ({ blob, name: blob.name })));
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
  if (!ready.value) return;
  clear();
  request.value = new AbortController();
  const { signal } = request.value;
  const stream = streaming.value;
  const responseFormat = output.value;
  const path = endpoint.value;
  const inputs = recordings.value;
  const t0 = performance.now();
  try {
    const f = new FormData();
    f.append('model', model.value);
    if (detecting.value) f.append('top_k', matches.value);
    else if (answering.value) {
      f.append('prompt', question.value.trim());
      if (system.value.trim()) f.append('system', system.value.trim());
      if (think.value) f.append('think', 'true');
      if (chunk.value !== '') f.append('prefill_chunk', chunk.value);
    } else f.append('response_format', responseFormat);
    for (const [key, value] of Object.entries(settings.value.options)) f.append(key, value);
    if (stream) {
      f.append('stream', 'true');
      if (options.value?.future_context_ms?.includes(context.value)) f.append('future_context_ms', context.value);
    }
    if (!classify.value && !detecting.value && !answering.value) {
      if (small.value && task.value === 'translate' && target.value.trim()) f.append('target_language', target.value.trim());
      if (!small.value && !nemotron.value && language.value.trim() && task.value === 'transcribe') f.append('language', language.value.trim());
      if (modes.value.includes(transcriptMode.value)) f.append('transcript_mode', transcriptMode.value);
      if (!greedy.value && !cohere.value && prompt.value.trim()) f.append('prompt', prompt.value.trim());
      if (!small.value && responseFormat === 'verbose_json') {
        f.append('timestamp_granularities[]', 'segment');
        if (words.value && options.value?.word_timestamps !== false) f.append('timestamp_granularities[]', 'word');
      }
    }
    await appendRecordings(f, store.api, inputs, signal);
    function accept(data, secs) {
      if (!data.file_id) {
        const list = Array.isArray(data) ? data : [data];
        if (list.length !== inputs.length) throw new Error('The number of results differs from the number of recordings.');
        if (classify.value && list.some(item => !item.emotions)) throw new Error('The model returned no emotion scores.');
      }
      result.value = { data, format: responseFormat, secs };
    }
    if (background.value?.enabled) {
      await background.value.submit(f, signal, accept);
      return;
    }
    const r = await store.api.raw(path, { method: 'POST', body: f, signal });
    const data = stream ? await transcriptStream(r, signal) : responseFormat.endsWith('json') ? await r.json() : { text: await r.text() };
    if (!signal.aborted) accept(data, (performance.now() - t0) / 1e3);
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) {
      live.value = '';
      request.value = null;
    }
  }
}

onUnmounted(() => {
  clear();
  for (const item of recordings.value) releaseUrl(item.url);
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
        <label v-if="canTranslate || canDetect || canAnswer" class="inline">Task
          <select v-model="task">
            <option value="transcribe">Write down what is said</option>
            <option v-if="canTranslate" value="translate">{{ small ? 'Translate speech' : 'Translate it to English' }}</option>
            <option v-if="canDetect" value="languages">Identify language</option>
            <option v-if="canAnswer" value="answers">Ask about the recording</option>
          </select>
        </label>
        <template v-if="detecting">
          <label class="inline">Languages to show <input type="number" class="num" v-model.number="matches" min="1" max="100" /></label>
          <p class="hint">Identify the most likely languages in each recording before transcription.</p>
        </template>
        <template v-else-if="answering">
          <label class="inline"><input type="checkbox" v-model="think" /> Enable reasoning</label>
          <details class="more">
            <summary>System prompt and prefill</summary>
            <label class="block">System prompt<textarea class="field" rows="3" v-model="system" placeholder="Model default"></textarea></label>
            <label class="inline">Prefill chunk (tokens) <input class="num" type="number" v-model.number="chunk" min="1" max="1024" placeholder="256" /></label>
            <p class="hint">Smaller chunks can reduce peak memory during prompt processing.</p>
          </details>
        </template>
        <template v-else>
          <p v-if="small" class="hint">The model detects the input language. Recordings can be up to five minutes. Results have no timestamps.</p>
          <label v-if="small && task === 'translate'" class="inline">Target language
            <input v-model="target" class="field" type="text" placeholder="English" />
          </label>
          <label v-if="!small && !nemotron && task === 'transcribe'" class="inline">Language <input v-model="language" class="num" type="text" placeholder="auto" spellcheck="false" aria-describedby="lang-hint" /></label>
          <p v-if="!small && !nemotron && task === 'transcribe'" id="lang-hint" class="hint">{{ greedy ? 'For multilingual v2 use a tag such as ru, en or ru-en.' : 'Use a code such as en, fr or ja.' }} Leave blank for the model’s default.</p>
          <label v-if="!small && !multiple" class="inline">Output
            <select v-model="displayFormat">
              <option v-if="!nemotron" value="verbose_json">Text with timings</option>
              <option value="text">Plain text</option>
              <option value="stream" :disabled="background?.enabled">Show text as it arrives</option>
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
          <label v-if="streaming && options?.future_context_ms?.length" class="inline">Lookahead
            <select v-model="context">
              <option value="">Model default</option>
              <option v-for="ms in options.future_context_ms" :key="ms" :value="ms">{{ ms }} ms</option>
            </select>
          </label>
          <p v-if="streaming" class="hint">Text arrives while the server processes the uploaded file. <template v-if="!nemotron">Choose text with timings for timestamps.</template></p>
          <label v-if="multiple && !small && !nemotron" class="inline"><input v-model="compact" type="checkbox" /> Skip timings for a smaller batch result</label>
          <label v-if="!small && output === 'verbose_json' && options?.word_timestamps !== false" class="inline"><input v-model="words" type="checkbox" /> Word timings</label>
        </template>
        <TranscriptionDecoding v-if="!greedy && !detecting" v-model="decoding" v-bind="controls" />
        <label v-if="!greedy && !detecting && !answering && !cohere" class="block">{{ small || nemotron ? 'Instructions' : 'Prompt (names, spelling, style)' }}
          <input v-model="prompt" class="field" type="text" spellcheck="false" />
        </label>
      </section>
    </SettingsPanel>

    <section class="pane" :aria-label="classify ? 'Emotion recognition' : answering ? 'Audio questions' : detecting ? 'Language detection' : 'Speech to text'">
      <div class="stack">
        <h2>{{ detecting ? 'Identify the spoken language' : answering ? 'Ask about a recording' : 'Audio' }}</h2>
        <div v-if="task === 'transcribe' && (canDetect || canAnswer)" class="row-actions wrap">
          <button type="button" v-if="canDetect" class="link" @click="task = 'languages'" :disabled="!!request">Identify language…</button>
          <button type="button" v-if="canAnswer" class="link" @click="task = 'answers'" :disabled="!!request">Ask about the recording…</button>
        </div>
        <button v-if="answering || detecting" type="button" class="link" @click="task = 'transcribe'" :disabled="!!request">Back to transcription</button>
        <div class="row-actions wrap">
          <label class="quiet as-button">Choose a file…<input class="sr-only" type="file" multiple accept="audio/*,video/*" @change="pickFile" /></label>
          <FileSource target="transcription" accept="audio,video" @pick="setAudio($event, $event.name)" @recordings="receiveClips" />
          <template v-if="preparing">
            <span role="status" class="hint">{{ preparing }}</span>
            <button type="button" class="link" @click="cancel">Cancel recording</button>
          </template>
          <button v-else-if="!recording" type="button" class="quiet" @click="player?.pause(); record()">Record</button>
          <button v-else type="button" class="primary rec" @click="stopRecording">Stop recording ({{ recSecs.toFixed(0) }} s)</button>
        </div>
        <p v-if="!input && !multiple && !recording" class="empty">Choose one or more audio or video files, or record from the microphone.</p>
        <div v-if="input || multiple" class="row-actions wrap">
          <span v-if="input">{{ input.name }}</span>
          <button type="button" class="link" @click="setRecordings([])">{{ multiple ? 'Remove recordings' : 'Remove recording' }}</button>
        </div>
        <WavSection v-if="input" :input="input" @selection="selectRange" />
        <p v-if="selection?.file && selection.file !== input && !detecting && !answering" class="hint">Transcript times start at the beginning of the selected range.</p>
        <template v-if="audio">
          <template v-if="multiple">
            <label class="block">Recording in batch
              <select class="field" v-model="index" aria-label="Recording in batch">
                <option v-for="(item, i) in recordings" :key="i" :value="i">{{ i + 1 }} of {{ recordings.length }} · {{ item.name }}</option>
              </select>
            </label>
            <p class="hint">All recordings use the same settings. Select a recording to hear it and review its result.</p>
          </template>
          <audio ref="player" :src="audio.url" controls class="player" :preload="audio.blob.file_id ? 'none' : 'metadata'"></audio>
        </template>
        <label v-if="answering" class="block">Question
          <textarea class="field" v-model="question" rows="3" dir="auto" placeholder="What was decided in this meeting?"></textarea>
        </label>
        <p v-if="identified && task === 'transcribe'" class="hint" role="status">
          Using language <strong>{{ identified }}</strong>{{ multiple ? ' for this batch' : '' }}.
          <button type="button" class="link" @click="language = ''">Use automatic language detection</button>
        </p>
        <MediaJobOption v-if="store.api.files.enabled" ref="background" :endpoint="endpoint" text-output
          :model="model" :disabled="!!request || streaming" />
        <p v-if="streaming && store.api.files.enabled" class="hint">Choose another output to run in the background.</p>
        <div>
          <button v-if="request" type="button" class="quiet" @click="clear">Cancel</button>
          <button v-else type="button" class="primary" :disabled="!ready" @click="run">{{ actions[task] }}</button>
        </div>
        <p v-if="!model" class="hint">Choose a speech model such as openai/whisper-small or an emotion model such as gigaam:emo.</p>
        <p v-if="issue || error" class="error" role="alert">{{ issue || error }}</p>
        <p v-if="request" class="working" role="status">Listening… long recordings take a while.</p>

        <pre v-if="live" class="out" dir="auto">{{ live }}</pre>
        <TextJobResult v-if="result" :data="result.data" :format="result.format" :secs="result.secs"
          :name="audio.name" :index="index" :player="player" :languages="detecting" :answer="answering" :choose-language="useLanguage" />
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack, .block { grid-template-columns: minmax(0, 1fr); overflow-wrap: anywhere; }
select, .field { min-width: 0; max-width: 100%; text-overflow: ellipsis; }
.rec {
  background: var(--error);
}
</style>
