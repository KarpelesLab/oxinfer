<script setup>
import MediaJobOption from './MediaJobOption.vue';
import OpenWith from './OpenWith.vue';
import SettingsPanel from './SettingsPanel.vue';
// Text to speech on the native backend (/v1/audio/speech): text in, a WAV file out, played here
// and saved on demand. Each clip stays in the list until the page is closed.
import { computed, inject, onActivated, onDeactivated, onUnmounted, ref, watch } from 'vue';
import DraftInsert from './DraftInsert.vue';
import MediaInput from './MediaInput.vue';
import { mediaUrl, releaseUrl } from '../lib/files.js';
import { wavResult } from '../lib/audio.js';
import { readSpeech, useSpeechPreview } from '../lib/speechStream.js';
import { modelsOf, store } from '../lib/native.js';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage', 'busy']);

const model = computed({ get: () => store.chosen.speech || '', set: (v) => (store.chosen.speech = v) });
// The model's voices (GET /v1/audio/voices, which loads the model when it is not loaded yet).
const voices = ref(null); // { data: [{id, name, label, language}], default, accepts_any, note }
const voicesError = ref('');
const voicesLoading = ref(false);
let voiceRequest;

async function loadVoices() {
  voiceRequest?.abort();
  const m = model.value;
  voices.value = null;
  voicesError.value = '';
  voicesLoading.value = !!m;
  if (!m) return;
  voiceRequest = new AbortController();
  const { signal } = voiceRequest;
  try {
    const v = await store.api.get(`v1/audio/voices?model=${encodeURIComponent(m)}`, { signal });
    if (signal.aborted) return;
    voices.value = v;
    if (voice.value && !v.data.some((x) => x.id === voice.value) && !v.accepts_any) voice.value = '';
  } catch (e) {
    if (!signal.aborted) voicesError.value = e.message;
  } finally {
    if (!signal.aborted) voicesLoading.value = false;
  }
}
watch(model, loadVoices, { immediate: true });

function voiceLabel(v) {
  const extra = [v.language, v.label && v.label !== v.name ? v.label : '', v.description].filter(Boolean).join(', ');
  return extra ? `${v.name} (${extra})` : v.name;
}
const example = 'Hello! This voice was made with oxinfer.';
const text = ref(example);
function insertText(value) {
  sound.value = false;
  batch.value = false;
  text.value = value;
}
const voice = ref('');
const selected = computed(() => modelsOf('speech').find((m) => m.id === model.value));
const small = computed(() => selected.value?.capabilities?.includes('text-to-audio') || voices.value?.family === 'zonos3_small');
const sound = ref(false);
const instructions = ref('');
const pauses = ref(true);
const guidance = [
  ['reference_cfg', 'Reference guidance'], ['instruction_cfg', 'Instruction guidance'], ['tag_cfg', 'Tag guidance'],
];
const clone = computed(() => selected.value?.capabilities?.includes('voice-cloning') && !sound.value);
const transcriptRequired = computed(() => selected.value?.voice_reference_text ?? (!small.value && voices.value?.family !== 'zonos'));
const batchAvailable = computed(() => selected.value?.audio_out !== 'lfm3_omni' && voices.value?.family !== 'lfm3_omni');
const samples = ref([]);
const multiReference = computed(() => small.value || ['drama', 'orpheus'].includes(voices.value?.family));
const references = computed({
  get: () => multiReference.value ? samples.value.map((item) => item.file) : samples.value[0]?.file,
  set(value) {
    const files = Array.isArray(value) ? value : value ? [value] : [];
    // Keep each transcript paired with its recording when one is removed.
    samples.value = files.map((file) => samples.value.find((s) => s.file === file) || { file, text: '' });
  },
});
const namedVoice = computed(() => !small.value && (!clone.value || !samples.value.length || voices.value?.family === 'drama'));
const batch = ref(false);
const live = ref(false);
const liveAvailable = computed(() => batchAvailable.value && !batch.value && typeof AudioContext === 'function');
const background = ref(null);
watch(batch, () => { live.value = false; });
const streaming = ref(false);
const { playing, received, startPreview, stopPreview, addPcm, finishPreview } = useSpeechPreview();
function pausePlayers() {
  for (const player of players.value) player.pause();
  for (const clip of clips.value) clip.autoplay = false;
}
const perLine = ref('');
const sampling = ref({});
const speakerMode = ref('');
const zonos = [
  ['speaker_cfg_scale', 'Speaker CFG'], ['loudness', 'Loudness'], ['fmax', 'Maximum frequency (Hz)'], ['speaking_rate', 'Speaking rate'],
];
const working = ref(false);
const ready = computed(() => !working.value && model.value && text.value.trim() && background.value?.ready !== false);
const error = ref('');
const clips = ref([]);
let controller;
let visible = true;
const players = ref([]);
const opening = inject('openingFile', null);
watch(working, value => emit('busy', value));
onActivated(() => {
  visible = true;
  if (opening?.value?.target === 'speech') sound.value = false;
});
onDeactivated(() => {
  visible = false;
  stopPreview();
  pausePlayers();
});
function clearClips() {
  stopPreview();
  pausePlayers();
  for (const clip of clips.value) releaseUrl(clip.url);
  clips.value = [];
}

watch(model, () => {
  background.value?.detach();
  controller?.abort();
  stopPreview();
  live.value = false;
  voice.value = error.value = '';
  samples.value = [];
  sound.value = false;
  pauses.value = true;
  instructions.value = '';
  perLine.value = speakerMode.value = '';
  sampling.value = {};
  batch.value = false;
});

function inputLines(value) {
  return value.split('\n').map((s) => s.trim()).filter(Boolean);
}

function batchClips(files, { data }, count) {
  if (!Array.isArray(data) || data.length !== count) throw new Error('Incomplete speech batch.');
  // Leave the job result intact for the Media jobs page.
  return [...data].sort((a, b) => a.index - b.index).map((item, i) =>
    wavResult(files, item.file_id ? item : item.audio, `speech-${i + 1}.wav`));
}

function addClips(results, { inputs, model, names, speaker, multiple }, autoplay = false, secs, metrics) {
  clips.value.unshift(...results.map((audio, i) => ({
    file: audio, url: mediaUrl(audio), autoplay: autoplay && i === 0 && visible,
    metrics, text: inputs[i], model, voice: names[i] || speaker, secs, multiple,
  })));
}

async function speak() {
  if (!ready.value) return;
  background.value?.detach();
  const multiple = batch.value && batchAvailable.value;
  const inputs = multiple ? inputLines(text.value) : [text.value.trim()];
  const body = { model: model.value, input: multiple ? inputs : inputs[0], response_format: 'wav' };
  const names = namedVoice.value && multiple && perLine.value.trim() ? inputLines(perLine.value) : [];
  const refs = clone.value ? [...samples.value] : [];
  let speaker = small.value ? (sound.value ? 'sound' : 'generated voice') : voice.value.trim() || 'default';
  if (small.value) {
    if (sound.value) body.generate = true;
    else {
      if (instructions.value.trim()) body.instructions = instructions.value.trim();
      body.pauses = pauses.value;
    }
  }
  const job = background.value?.enabled;
  const stream = !job && liveAvailable.value && live.value;
  const files = store.api.files;
  for (const [key, value] of Object.entries(sampling.value)) {
    if (sound.value && key.endsWith('_cfg')) continue;
    if (Number.isFinite(value)) body[key] = value;
  }
  if (speakerMode.value && !refs.length) body.speaker_mode = speakerMode.value;
  if (stream) {
    // Reference mode combines all audio chunks in one completed file.
    body.stream_format = 'sse';
    body.response_format = 'pcm';
  } else if (files.reference()) body.file_mode = 'reference';
  error.value = '';
  working.value = true;
  controller = new AbortController();
  const { signal } = controller;
  const t0 = performance.now();
  try {
    if (inputs.length > 64) throw new Error('Use at most 64 lines per batch.');
    if (small.value && body.max_tokens !== undefined) {
      if (!Number.isInteger(body.max_tokens) || body.max_tokens < 1 || body.max_tokens > 9000) throw new Error('Use a whole number of frames from 1 to 9000.');
      body.max_frames = body.max_tokens;
      delete body.max_tokens;
    }
    if (names.length) {
      if (names.length !== inputs.length) throw new Error('Enter one voice per line of speech.');
      body.voice = names;
    } else if (namedVoice.value && voice.value.trim()) body.voice = voice.value.trim();
    pausePlayers();
    streaming.value = stream;
    startPreview(stream);
    if (refs.length) {
      if (refs.length > 16) throw new Error('Use at most 16 voice references.');
      if (transcriptRequired.value || (small.value && refs.some((s) => s.text.trim()))) {
        const texts = refs.map((s) => s.text.trim());
        if (texts.some((t) => !t)) throw new Error('Enter the words spoken in each reference.');
        body.voice_reference_text = texts.length > 1 ? texts : texts[0];
      }
      speaker = refs.map((item) => item.file.name).join(', ');
      const media = [];
      for (const { file } of refs) media.push(await files.dataUrl(file, signal));
      body.voice_reference = media.length > 1 ? media : media[0];
    }

    const draft = { inputs, model: body.model, names, speaker, multiple };
    if (job) {
      await background.value.submit(body, signal, result => {
        const clips = multiple ? batchClips(files, result, inputs.length) : [wavResult(files, result, 'speech.wav')];
        addClips(clips, draft);
      });
      return;
    }
    const r = await store.api.raw('v1/audio/speech', { method: 'POST', json: body, signal });
    let results, metrics;
    if (stream) {
      let first;
      const clip = await readSpeech(r, signal, (pcm, rate, duration) => {
        first ??= (performance.now() - t0) / 1e3;
        addPcm(pcm, rate, duration);
      });
      finishPreview();
      results = [clip.wav];
      metrics = { first, duration: clip.duration, rate: clip.rate, tokens: clip.tokens };
    } else if (multiple) results = batchClips(files, await r.json(), inputs.length);
    else results = [await files.media(r, { name: 'speech.wav', type: 'audio/wav' })];
    if (signal.aborted) return;
    addClips(results, draft, !stream, (performance.now() - t0) / 1e3, metrics);
  } catch (e) {
    stopPreview();
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (signal.aborted) stopPreview();
    streaming.value = false;
    working.value = false;
    controller = null;
  }
}

function name(c, i) {
  return `oxinfer-speech-${clips.value.length - i}.wav`;
}

function onKey(e) {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    speak();
  }
}

function leave() {
  background.value?.detach();
  voiceRequest?.abort();
  controller?.abort();
  clearClips();
}
window.addEventListener('pagehide', leave);
onUnmounted(() => {
  window.removeEventListener('pagehide', leave);
  leave();
});
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model" label="Model and voice">
      <ModelPicker v-model="model" kind="speech" title="Text-to-speech model" @manage="emit('manage')" />
      <section aria-labelledby="tts-set-h">
        <h2 id="tts-set-h">Voice and sampling</h2>
        <template v-if="small">
          <label class="inline">Generate
            <select v-model="sound">
              <option :value="false">Speech</option>
              <option :value="true">Sound from a description</option>
            </select>
          </label>
          <label v-if="!sound" class="block">Voice instructions
            <textarea v-model="instructions" class="field" rows="3" placeholder="A warm, relaxed voice with a gentle rhythm"></textarea>
          </label>
        </template>
        <template v-if="clone">
          <MediaInput target="speech" label="Voice reference" accept="audio" :multiple="multiReference" v-model="references" />
          <p v-if="small" class="hint">Use up to 16 clips, one per speaker. Each needs at least one second. Keep the total under four minutes. Transcripts are optional.</p>
          <p v-else-if="multiReference" class="hint">Add up to 16 clips with one transcript per clip.</p>
          <template v-if="transcriptRequired || small">
            <label v-for="(sample, i) in samples" :key="i" class="block">
              {{ samples.length > 1 ? `Reference transcript ${i + 1} · ${sample.file.name}` : 'Reference transcript' }}
              <textarea class="field" rows="2" v-model="sample.text" placeholder="Exact words in the clip"></textarea>
            </label>
          </template>
        </template>
        <template v-if="namedVoice">
          <label v-if="voices && voices.data.length && !voices.accepts_any" class="block">Voice
            <select v-model="voice" class="field" data-testid="voice-picker">
              <option value="">Default{{ voices.default ? ` (${voices.default})` : '' }}</option>
              <option v-for="v in voices.data" :key="v.id" :value="v.id">{{ voiceLabel(v) }}</option>
            </select>
          </label>
          <label v-else class="block">Voice
            <input v-model="voice" class="field" type="text" list="voices" placeholder="the model’s default" spellcheck="false" />
          </label>
          <datalist id="voices"><option v-for="v in voices?.data || []" :key="v.id" :value="v.id"></option></datalist>
          <label v-if="batch && batchAvailable" class="block">Voices by line (optional)
            <textarea class="field" v-model="perLine" rows="3" placeholder="One voice ID per line, or use the same voice throughout"></textarea>
          </label>
        </template>
        <p v-if="voicesLoading && !small" class="hint" role="status">Loading the model to list its voices…</p>
        <p v-else-if="voices && !small" class="hint">{{ voices.data.length }} voice{{ voices.data.length === 1 ? '' : 's' }}<template v-if="voices.note">: {{ voices.note }}</template>.</p>
        <p v-if="voicesError" class="error" role="alert">{{ voicesError }} <button type="button" class="link" @click="loadVoices">Retry voices</button></p>
        <label class="inline">Temperature <input v-model="sampling.temperature" class="num" type="number" min="0" max="2" step="0.1" placeholder="default" /></label>
        <label class="inline">Top-p <input v-model="sampling.top_p" class="num" type="number" min="0.05" max="1" step="0.05" placeholder="default" /></label>
        <label v-if="small || ['zonos', 'drama', 'arktts'].includes(voices?.family)" class="inline">Top-k <input v-model="sampling.top_k" class="num" type="number" min="1" placeholder="default" /></label>
        <label v-if="batchAvailable" class="inline">{{ small ? 'Max frames (15/s)' : 'Max tokens' }} <input v-model="sampling.max_tokens" class="num" type="number" min="1" :max="small ? 9000 : null" placeholder="default" /></label>
        <label v-if="!['drama', 'arktts'].includes(voices?.family)" class="inline">Repetition penalty <input v-model="sampling.repetition_penalty" class="num" type="number" min="1" :max="small ? 5 : 2" step="0.05" placeholder="default" /></label>
        <label class="inline">Seed <input v-model="sampling.seed" class="num" type="number" min="0" placeholder="random" /></label>
      </section>
      <section v-if="small && !sound">
        <h2>Speech guidance</h2>
        <label class="inline"><input v-model="pauses" type="checkbox" /> Include pauses</label>
        <label class="inline" v-for="[key, label] in guidance" :key="key">{{ label }}
          <input v-model="sampling[key]" class="num" type="number" min="1" max="5" step="0.1" placeholder="default" />
        </label>
      </section>
      <section v-if="voices?.family === 'zonos'">
        <h2>ZONOS3 speaker</h2>
        <label v-if="!samples.length" class="inline">Mode
          <select v-model="speakerMode">
            <option value="">Model default</option>
            <option value="embedding">Embedding</option>
            <option value="reference">Reference</option>
          </select>
        </label>
        <label class="inline" v-for="[key, label] in zonos" :key="key">{{ label }}
          <input v-model="sampling[key]" class="num" type="number" step="any" placeholder="default" />
        </label>
      </section>
    </SettingsPanel>

    <section class="pane" aria-label="Text to speech">
      <div class="stack">
        <DraftInsert target="speak" :draft="text" :example="example" @insert="insertText" />
        <h2>{{ sound ? 'Describe the sound' : 'Text' }}</h2>
        <p v-if="small && !sound" class="hint">Start each dialogue turn with <code>[speaker:1]</code>, <code>[speaker:2]</code> and so on, in the order of the clips. Add cues such as <code>[laughs]</code> or <code>[pause:0.5]</code> in the text.</p>
        <label v-if="batchAvailable" class="inline"><input type="checkbox" v-model="batch" /> Generate one clip per line (up to 64)</label>
        <template v-if="liveAvailable">
          <label class="inline"><input type="checkbox" v-model="live" :disabled="working || background?.enabled" /> Play while generating</label>
          <p v-if="live" class="hint">Receive audio directly and keep a WAV in this tab. Some voices send the whole clip at once.</p>
        </template>
        <MediaJobOption v-if="store.api.files.enabled" ref="background" endpoint="v1/audio/speech" :model="model"
          :disabled="working || (liveAvailable && live)" />
        <textarea v-model="text" class="field big" rows="5" :aria-label="sound ? 'Sound description' : 'Text to say'" @keydown="onKey"></textarea>
        <div>
          <button type="button" class="primary" :disabled="!ready" @click="speak">{{ sound ? (working ? 'Generating…' : 'Generate sound') : (working ? 'Speaking…' : 'Speak') }}</button>
          <button v-if="working" type="button" class="quiet" @click="controller?.abort()">Cancel</button>
          <span v-else class="hint key-hint">Ctrl+Enter</span>
          <button v-if="playing" type="button" class="link" @click="stopPreview">Stop playback</button>
        </div>
        <p v-if="!model" class="hint">Set up a text-to-speech model first, such as an Orpheus GGUF.</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
        <p v-if="working" class="working" role="status">
          <template v-if="streaming && received">Received {{ received.toFixed(1) }} s of audio…</template>
          <template v-else>Generating the audio…</template>
        </p>

        <p v-if="!clips.length && !working && !background?.enabled" class="empty">Write something, then press Speak.</p>
        <button v-if="clips.length" type="button" class="link" @click="clearClips">Clear audio results</button>
        <ul class="plain clips">
          <li v-for="(c, i) in clips" :key="c.url" class="clip">
            <p class="said">{{ c.text }}</p>
            <audio ref="players" :src="c.url" controls class="player" :preload="c.multiple || c.file.file_id ? 'none' : 'metadata'" :autoplay="i === 0 && c.autoplay" @play="stopPreview"></audio>
            <p class="hint">
              {{ c.model }} · {{ c.voice }} ·
              <template v-if="c.secs != null">{{ c.secs.toFixed(1) }} s {{ c.multiple ? 'for batch' : 'to make' }} · </template>
              <template v-else>Background job · </template>
              <template v-if="c.metrics">
                {{ c.metrics.first.toFixed(2) }} s to first audio · {{ c.metrics.duration.toFixed(1) }} s at {{ c.metrics.rate }} Hz ·
                <template v-if="c.metrics.tokens != null">{{ c.metrics.tokens }} output tokens · </template>
              </template>
              <a :href="c.url" :download="name(c, i)">Download WAV</a>
            </p>
            <OpenWith :file="c.file" :name="name(c, i)" from="speech" />
          </li>
        </ul>
      </div>
    </section>
  </main>
</template>

<style scoped>
.big {
  max-width: 68ch;
  resize: vertical;
}
.clip {
  overflow-wrap: anywhere;
  padding: 0.75rem 0;
  border-bottom: 1px solid var(--line);
  max-width: 68ch;
}
.said {
  margin: 0 0 0.4rem;
  padding-left: 0.8rem;
  border-left: 3px solid var(--verdigris);
  white-space: pre-wrap;
}
.key-hint {
  margin-left: 0.75rem;
}
</style>
