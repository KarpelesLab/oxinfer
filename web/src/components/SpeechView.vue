<script setup>
// Text to speech on the native backend (/v1/audio/speech): text in, a WAV file out, played here
// and saved on demand. Each clip stays in the list until the page is closed.
import { computed, onUnmounted, ref, watch } from 'vue';
import MediaInput from './MediaInput.vue';
import { mediaUrl, releaseUrl } from '../lib/files.js';
import { wavResult } from '../lib/audio.js';
import { modelsOf, store } from '../lib/native.js';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage']);

const model = computed({ get: () => store.chosen.speech || '', set: (v) => (store.chosen.speech = v) });
// The model's voices (GET /v1/audio/voices, which loads the model when it is not loaded yet).
const voices = ref(null); // { data: [{id, name, label, language}], default, accepts_any, note }
const voicesError = ref('');
const voicesLoading = ref(false);
let voicesFor = '';

async function loadVoices() {
  const m = model.value;
  if (!m || voicesFor === m) return;
  voicesFor = m;
  voices.value = null;
  voicesError.value = '';
  voicesLoading.value = true;
  try {
    const v = await store.api.get(`v1/audio/voices?model=${encodeURIComponent(m)}`);
    if (voicesFor !== m) return;
    voices.value = v;
    if (voice.value && !v.data.some((x) => x.id === voice.value) && !v.accepts_any) voice.value = '';
  } catch (e) {
    if (voicesFor === m) voicesError.value = e.message;
    voicesFor = '';
  }
  voicesLoading.value = false;
}
watch(model, loadVoices, { immediate: true });
function voiceLabel(v) {
  const extra = [v.language, v.label && v.label !== v.name ? v.label : '', v.description].filter(Boolean).join(', ');
  return extra ? `${v.name} (${extra})` : v.name;
}
const text = ref('Hello! This voice was made on your own computer.');
const voice = ref('');
const selected = computed(() => modelsOf('speech').find((m) => m.id === model.value));
const clone = computed(() => selected.value?.capabilities?.includes('voice-cloning'));
const transcriptRequired = computed(() => selected.value?.voice_reference_text ?? voices.value?.family !== 'zonos');
const batchAvailable = computed(() => selected.value?.audio_out !== 'lfm3_omni' && voices.value?.family !== 'lfm3_omni');
const reference = ref(null);
const transcript = ref('');
const batch = ref(false);
const perLine = ref('');
const sampling = ref({});
const speakerMode = ref('');
const zonos = [
  ['speaker_cfg_scale', 'Speaker CFG'], ['loudness', 'Loudness'], ['fmax', 'Maximum frequency (Hz)'], ['speaking_rate', 'Speaking rate'],
];
const working = ref(false);
const error = ref('');
const clips = ref([]);
let controller;

watch(model, () => {
  controller?.abort();
  reference.value = null;
  transcript.value = perLine.value = speakerMode.value = '';
  sampling.value = {};
  batch.value = false;
});

function inputLines(value) {
  return value.split('\n').map((s) => s.trim()).filter(Boolean);
}

async function speak() {
  if (working.value || !text.value.trim() || !model.value) return;
  const multiple = batch.value && batchAvailable.value;
  const inputs = multiple ? inputLines(text.value) : [text.value.trim()];
  const body = { model: model.value, input: multiple ? inputs : inputs[0], response_format: 'wav' };
  const names = multiple && perLine.value.trim() ? inputLines(perLine.value) : [];
  const useReference = clone.value && reference.value;
  let speaker = voice.value.trim() || 'default';
  const files = store.api.files;
  for (const [key, value] of Object.entries(sampling.value)) if (Number.isFinite(value)) body[key] = value;
  if (speakerMode.value) body.speaker_mode = speakerMode.value;
  if (files.reference()) body.file_mode = 'reference';
  error.value = '';
  working.value = true;
  controller = new AbortController();
  const { signal } = controller;
  const t0 = performance.now();
  try {
    if (inputs.length > 64) throw new Error('Use at most 64 lines per batch.');
    if (useReference) {
      if (transcriptRequired.value) {
        if (!transcript.value.trim()) throw new Error('Enter the words spoken in the reference.');
        body.voice_reference_text = transcript.value.trim();
      }
      speaker = useReference.name;
      body.voice_reference = await files.dataUrl(useReference, signal);
    } else if (names.length) {
      if (names.length !== inputs.length) throw new Error('Enter one voice per line of speech.');
      body.voice = names;
    } else if (voice.value.trim()) body.voice = voice.value.trim();

    const r = await store.api.raw('v1/audio/speech', { method: 'POST', json: body, signal });
    let results;
    if (multiple) {
      const { data } = await r.json();
      if (!Array.isArray(data) || data.length !== inputs.length) throw new Error('Incomplete speech batch.');
      results = data.sort((a, b) => a.index - b.index).map((item, i) =>
        wavResult(files, item.file_id ? item : item.audio, `speech-${i + 1}.wav`));
    } else results = [await files.media(r, { name: 'speech.wav', type: 'audio/wav' })];
    if (signal.aborted) return;
    const secs = (performance.now() - t0) / 1e3;
    clips.value.unshift(...results.map((audio, i) => ({
      url: mediaUrl(audio), text: inputs[i], voice: !useReference && names[i] || speaker, secs, multiple,
    })));
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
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

onUnmounted(() => {
  controller?.abort();
  clips.value.forEach((c) => releaseUrl(c.url));
});
</script>

<template>
  <main class="layout">
    <aside class="side">
      <ModelPicker v-model="model" kind="speech" title="Text-to-speech model" @manage="emit('manage')" />
      <section aria-labelledby="tts-set-h">
        <h2 id="tts-set-h">Voice and sampling</h2>
        <template v-if="clone">
          <MediaInput label="Voice reference" accept="audio" v-model="reference" />
          <label v-if="reference && transcriptRequired" class="block">Reference transcript
            <textarea class="field" rows="2" v-model="transcript" placeholder="Exact words in the clip"></textarea>
          </label>
        </template>
        <template v-if="!clone || !reference">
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
        <p v-if="voicesLoading" class="hint" role="status">Loading the model to list its voices…</p>
        <p v-else-if="voices" class="hint">{{ voices.data.length }} voice{{ voices.data.length === 1 ? '' : 's' }}<template v-if="voices.note">: {{ voices.note }}</template>.</p>
        <p v-if="voicesError" class="error" role="alert">Voices: {{ voicesError }}</p>
        <label class="inline">Temperature <input v-model="sampling.temperature" class="num" type="number" min="0" max="2" step="0.1" placeholder="default" /></label>
        <label class="inline">Top-p <input v-model="sampling.top_p" class="num" type="number" min="0.05" max="1" step="0.05" placeholder="default" /></label>
        <label v-if="['zonos', 'drama', 'arktts'].includes(voices?.family)" class="inline">Top-k <input v-model="sampling.top_k" class="num" type="number" min="1" placeholder="default" /></label>
        <label v-if="batchAvailable" class="inline">Max tokens <input v-model="sampling.max_tokens" class="num" type="number" min="1" placeholder="default" /></label>
        <label v-if="!['drama', 'arktts'].includes(voices?.family)" class="inline">Repetition penalty <input v-model="sampling.repetition_penalty" class="num" type="number" min="1" max="2" step="0.05" placeholder="default" /></label>
        <label class="inline">Seed <input v-model="sampling.seed" class="num" type="number" min="0" placeholder="random" /></label>
      </section>
      <section v-if="voices?.family === 'zonos'">
        <h2>ZONOS3 speaker</h2>
        <label class="inline">Mode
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
    </aside>

    <section class="pane" aria-label="Text to speech">
      <div class="stack">
        <h2>Text</h2>
        <label v-if="batchAvailable" class="inline"><input type="checkbox" v-model="batch" /> Generate one clip per line (up to 64)</label>
        <textarea v-model="text" class="field big" rows="5" aria-label="Text to say" @keydown="onKey"></textarea>
        <div>
          <button type="button" class="primary" :disabled="!model || !text.trim() || working" @click="speak">{{ working ? 'Speaking…' : 'Speak' }}</button>
          <button v-if="working" type="button" class="quiet" @click="controller?.abort()">Cancel</button>
          <span v-else class="hint key-hint">Ctrl+Enter</span>
        </div>
        <p v-if="!model" class="hint">Set up a text-to-speech model first, such as an Orpheus GGUF.</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
        <p v-if="working" class="working" role="status">Generating the audio…</p>

        <p v-if="!clips.length && !working" class="empty">Write something, then press Speak.</p>
        <ul class="plain clips">
          <li v-for="(c, i) in clips" :key="c.url" class="clip">
            <p class="said">{{ c.text }}</p>
            <audio :src="c.url" controls class="player" :autoplay="i === 0"></audio>
            <p class="hint">
              {{ c.voice }} · {{ c.secs.toFixed(1) }} s {{ c.multiple ? 'for batch' : 'to make' }} ·
              <a :href="c.url" :download="name(c, i)">Download WAV</a>
            </p>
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
