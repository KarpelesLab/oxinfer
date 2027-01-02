<script setup>
import SettingsPanel from './SettingsPanel.vue';
// Voice chat on the native backend: a recording (or typed text, for LFM3-Omni) in, the model's
// spoken answer out, through /v1/chat/completions with modalities ["text", "audio"]. LFM3-Omni
// answers in text and speech; Haru listens to the recording as a live conversation and answers
// in speech (in the voice of a reference clip, when one is given).
import { computed, onUnmounted, ref, watch } from 'vue';
import { store, modelsOf, voiceFamily } from '../lib/native.js';
import FileSource from './FileSource.vue';
import { mediaUrl, releaseUrl } from '../lib/files.js';
import { useRecorder } from '../lib/recorder.js';
import { readVoice, useSpeechPreview } from '../lib/speechStream.js';
import { toWav, wavResult } from '../lib/audio.js';
import { voiceFields, voiceOptions } from '../lib/voice.js';
import MediaInput from './MediaInput.vue';
import ImageTokens, { imageTokenIssue } from './ImageTokens.vue';
import CopyText from './CopyText.vue';
import TextActions from './TextActions.vue';
import OpenWith from './OpenWith.vue';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage']);

const model = computed({ get: () => store.chosen.voice || '', set: (v) => (store.chosen.voice = v) });
const selected = computed(() => modelsOf('voice').find((m) => m.id === model.value));
const family = computed(() => voiceFamily(selected.value));
const canSee = computed(() => family.value === 'lfm3_omni' &&
  (!selected.value?.capabilities?.length || selected.value.capabilities.includes('image-input')));
const images = ref([]);
const imageTokens = ref('');
const fields = computed(() => voiceFields(family.value));
const sampling = ref({});
const options = computed(() => voiceOptions(fields.value, sampling.value));
const issue = computed(() => options.value.error || (canSee.value && images.value.length && imageTokenIssue(imageTokens.value)) || '');
const text = ref('');
const system = ref('');
const reference = ref(null); // { blob, name }
const reading = ref('');
let decodeId = 0;
const pending = ref(null); // { blob, url, name }: the recording to send
const working = ref(false);
const error = ref('');
const liveAvailable = typeof AudioContext === 'function';
const live = ref(false);
const partial = ref('');
const players = ref([]);
const { playing, received, startPreview, stopPreview, addPcm, finishPreview } = useSpeechPreview();
let sequence = 0;
const turns = ref([]); // { user: {text, url}, reply: {text, url, secs, duration} }

const { recording, preparing, recSecs, record, stopRecording, cancel } = useRecorder(error, (blob) =>
  setPending(blob, 'recording.wav'));

function setPending(blob, name) {
  cancel();
  releaseUrl(pending.value?.url);
  pending.value = blob ? { blob, name, url: mediaUrl(blob) } : null;
}

async function decode(e, voice = false) {
  const f = e.target.files?.[0];
  e.target.value = '';
  if (!f || working.value) return;
  const id = ++decodeId;
  reading.value = f.name;
  error.value = '';
  try {
    const blob = await toWav(f, 24000);
    if (decodeId !== id) return;
    if (voice) reference.value = { blob, name: f.name };
    else setPending(blob, f.name);
  } catch (err) {
    if (decodeId === id) error.value = `${f.name} could not be decoded (${err.message || err}).`;
  } finally {
    if (decodeId === id) reading.value = '';
  }
}

function clearInputs() {
  ++decodeId;
  reading.value = '';
  images.value = [];
  imageTokens.value = '';
  reference.value = null;
}

let controller;
function pausePlayers() {
  for (const player of players.value) player.pause();
}
watch(model, () => {
  controller?.abort();
  stopPreview();
  pausePlayers();
  clearInputs();
  cancel();
  sampling.value = {};
  error.value = partial.value = '';
  live.value = false;
});

const canSend = computed(() => selected.value && !working.value && !reading.value && !recording.value && !preparing.value && !issue.value &&
  (pending.value || (family.value === 'lfm3_omni' && text.value.trim()) || (canSee.value && images.value.length)));

async function send() {
  if (!canSend.value) return;
  error.value = '';
  working.value = true;
  const t0 = performance.now();
  const stream = liveAvailable && live.value;
  const pictures = canSee.value ? images.value : [];
  const budget = pictures.length && imageTokens.value;
  const user = { text: family.value === 'haru' ? '' : text.value.trim(), url: pending.value?.url || '', images: pictures.map(f => f.name) };
  const body = { ...options.value.options, model: model.value, modalities: ['text', 'audio'], audio: { format: 'wav' }, messages: [] };
  const files = store.api.files;
  if (stream) {
    body.stream = true;
    body.stream_options = { include_usage: true };
    body.audio.format = 'pcm16';
  } else if (files.reference()) body.file_mode = 'reference';
  if (system.value.trim()) body.messages.push({ role: 'system', content: system.value.trim() });
  const haru = family.value === 'haru';
  controller = new AbortController();
  const { signal } = controller;
  try {
    pausePlayers();
    startPreview(stream);
    const content = [];
    for (const image of pictures) {
      const value = await files.dataUrl(image, signal);
      content.push(value.startsWith('file-') ? { type: 'image_url', file_id: value } : { type: 'image_url', image_url: { url: value } });
    }
    if (pending.value) {
      const value = await files.dataUrl(pending.value.blob, signal, 'recording.wav');
      if (value.startsWith('file-')) content.push({ type: 'input_audio', file_id: value });
      else content.push({ type: 'input_audio', input_audio: { data: value.split(',')[1], format: 'wav' } });
    }
    if (user.text && !haru) content.push({ type: 'text', text: user.text });
    body.messages.push({ role: 'user', content, ...(budget ? { max_soft_tokens: budget } : {}) });
    if (haru && reference.value) body.audio.voice_reference = await files.dataUrl(reference.value.blob, signal, 'voice.wav');
    let reply;
    if (stream) {
      const r = await store.api.raw('v1/chat/completions', { method: 'POST', json: body, signal });
      let first;
      const clip = await readVoice(r, signal, (pcm, rate, duration) => {
        first ??= (performance.now() - t0) / 1e3;
        addPcm(pcm, rate, duration);
      }, s => { partial.value = s; });
      finishPreview();
      reply = { ...clip, first };
    } else {
      const r = await store.api.post('v1/chat/completions', body, { signal });
      if (signal.aborted) return;
      const choice = r.choices?.[0];
      const a = choice?.message?.audio;
      reply = {
        wav: wavResult(files, a, 'reply.wav'), text: a.transcript || choice.message.content || '',
        duration: a.duration || 0, rate: a.sample_rate, finish: choice.finish_reason, tokens: r.usage?.completion_tokens,
      };
    }
    if (signal.aborted) return;
    reply.url = mediaUrl(reply.wav);
    reply.autoplay = !stream;
    reply.secs = (performance.now() - t0) / 1e3;
    turns.value.unshift({ id: ++sequence, model: body.model, user, reply });
    pending.value = null; // its URL stays with the turn
    images.value = [];
    if (!haru) text.value = '';
  } catch (e) {
    stopPreview();
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (signal.aborted) stopPreview();
    partial.value = '';
    working.value = false;
    controller = null;
  }
}

function leave() {
  controller?.abort();
  stopPreview();
  pausePlayers();
  setPending(null);
  clearInputs();
  for (const t of turns.value) {
    releaseUrl(t.user.url);
    releaseUrl(t.reply.url);
  }
  turns.value = [];
}
window.addEventListener('pagehide', leave);
onUnmounted(() => {
  window.removeEventListener('pagehide', leave);
  leave();
});
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <ModelPicker v-model="model" kind="voice" title="Voice-chat model" @manage="emit('manage')" />
      <section aria-labelledby="voice-set-h">
        <h2 id="voice-set-h">Settings</h2>
        <label class="block">{{ family === 'haru' ? 'Character card' : 'System prompt' }}
          <textarea v-model="system" class="field" rows="3" :placeholder="family === 'haru' ? 'who the model is (optional)' : 'default: Respond with interleaved text and audio.'"></textarea>
        </label>
        <template v-if="family === 'haru'">
          <label class="block">Voice reference
            <input type="file" accept="audio/*" :disabled="working || !!reading" @change="decode($event, true)" />
          </label>
          <FileSource v-if="!working && !reading" accept="audio" label="Reuse voice reference" @pick="reference = { blob: $event, name: $event.name }" />
          <p class="hint">{{ reference ? `Speaking as ${reference.name}.` : 'A clip of the voice Haru should speak with (optional).' }}
            <button v-if="reference" type="button" :disabled="working" class="link" @click="reference = null">Remove</button></p>
        </template>
        <label v-for="field in fields" :key="field.key" class="inline">
          {{ field.label }}
          <input v-model="sampling[field.key]" class="num" type="number" :min="field.min" :max="field.max" :step="field.step || 1"
            :placeholder="field.placeholder || 'default'" :disabled="working" />
        </label>
        <p v-if="family === 'lfm3_omni'" class="hint">Each slot holds one text token or 80 ms of speech.</p>
        <label v-if="liveAvailable" class="inline"><input type="checkbox" v-model="live" :disabled="working" /> Play while generating</label>
        <p v-if="live" class="hint">{{ family === 'haru' ? 'Hear the reply as it arrives.' : 'Read the transcript as it arrives. Speech follows once the model finishes.' }} The WAV stays in this tab.</p>
      </section>
    </SettingsPanel>

    <section class="pane" aria-label="Voice chat">
      <div class="stack">
        <h2>Ask for a spoken reply</h2>
        <p class="hint">Each request stands alone. Earlier recordings and replies stay out of the next request.</p>
        <div class="row">
          <template v-if="preparing">
            <span role="status" class="hint">{{ preparing }}</span>
            <button type="button" class="link" @click="cancel">Cancel recording</button>
          </template>
          <button v-else-if="!recording" type="button" class="quiet" :disabled="working || !!reading" @click="record">Record</button>
          <button v-else type="button" class="primary rec" @click="stopRecording">Stop recording ({{ recSecs.toFixed(0) }} s)</button>
          <label class="quiet file">Choose a file <input type="file" accept="audio/*,video/*" :disabled="working || !!reading" data-testid="voice-file" @change="decode($event)" /></label>
        </div>
        <p v-if="reading" class="hint" role="status">Reading {{ reading }}…</p>
        <FileSource v-if="!working && !reading" accept="audio" target="voice" label="Reuse recording" @pick="setPending($event, $event.name)" />
        <div v-if="pending" class="pending">
          <audio :src="pending.url" controls class="player"></audio>
          <span class="hint">{{ pending.name }} <button type="button" class="link" :disabled="working" @click="setPending(null)">Remove</button></span>
        </div>
        <template v-if="canSee && !working">
          <MediaInput v-model="images" label="Images" accept="image" target="voice-image" multiple />
          <ImageTokens v-if="images.length" v-model="imageTokens" />
        </template>
        <textarea
          v-if="family !== 'haru'"
          :disabled="working"
          v-model="text"
          class="field big"
          rows="2"
          :placeholder="pending ? 'optional: a question about the recording' : 'or type a question'"
          aria-label="Text"
        ></textarea>
        <div>
          <button type="button" class="primary" :disabled="!canSend" data-testid="voice-send" @click="send">{{ working ? 'Answering…' : 'Send' }}</button>
          <button v-if="working" type="button" class="quiet" @click="controller?.abort()">Cancel</button>
          <button v-if="playing" type="button" class="link" @click="stopPreview">Stop playback</button>
        </div>
        <p v-if="!model" class="hint">Set up a model that answers in speech first: LiquidAI/LFM3-Omni-2B or higurashi-ai/Haru-4B.</p>
        <p v-if="family === 'haru'" class="hint">Haru hears the recording as a live conversation, then answers in speech.</p>
        <p v-if="issue || error" class="error" role="alert">{{ issue || error }}</p>
        <p v-if="working" class="working" role="status">
          {{ live && received ? 'Received ' + received.toFixed(1) + ' s of audio…' : 'The model is listening and answering…' }}
        </p>
        <p v-if="partial" class="said" dir="auto">{{ partial }}</p>
        <p v-if="!turns.length && !working" class="empty">
          {{ canSee ? 'Record a question, type one or add pictures.' : 'Record a question or choose a recording.' }}
        </p>

        <ul class="plain turns">
          <li v-for="(t, i) in turns" :key="t.id" class="turn">
            <div class="you">
              <p class="who">You</p>
              <p v-if="t.user.images.length" class="hint">{{ t.user.images.join(', ') }}</p>
              <p v-if="t.user.text" class="said">{{ t.user.text }}</p>
              <audio v-if="t.user.url" :src="t.user.url" controls class="player"></audio>
            </div>
            <div class="model">
              <p class="who">{{ t.model }}</p>
              <p class="said" data-testid="voice-transcript">{{ t.reply.text || '(no text)' }}</p>
              <audio ref="players" :src="t.reply.url" controls class="player" :autoplay="i === 0 && t.reply.autoplay" @play="stopPreview" data-testid="voice-reply"></audio>
              <p class="hint" v-if="t.reply.rate || t.reply.tokens || t.reply.finish === 'length'">
                <template v-if="t.reply.first != null">First audio {{ t.reply.first.toFixed(2) }} s · </template>
                <template v-if="t.reply.rate">{{ t.reply.rate }} Hz</template>
                <template v-if="t.reply.tokens"> · {{ t.reply.tokens }} output tokens</template>
                <template v-if="t.reply.finish === 'length'"> · Reply limit reached</template>
              </p>
              <p class="hint">{{ t.reply.duration.toFixed(1) }} s of audio · {{ t.reply.secs.toFixed(1) }} s to make · <a :href="t.reply.url" :download="`oxinfer-reply-${turns.length - i}.wav`">Download WAV</a></p>
              <div class="row-actions wrap">
                <CopyText v-if="t.reply.text" :text="t.reply.text" label="Copy spoken reply" />
                <TextActions :text="t.reply.text" />
                <OpenWith :file="t.reply.wav" from="voice" :name="`oxinfer-reply-${t.id}.wav`" :disabled="working" />
              </div>
            </div>
          </li>
        </ul>
      </div>
    </section>
  </main>
</template>

<style scoped>
.turns, .stack .hint, .said { overflow-wrap: anywhere; }
.turn { grid-template-columns: minmax(0, 1fr); }
.player { max-width: 100%; }
.big {
  max-width: 68ch;
  resize: vertical;
}
.row {
  display: flex;
  gap: 0.6rem;
  align-items: center;
  flex-wrap: wrap;
}
.file input {
  display: none;
}
.file {
  cursor: pointer;
  display: inline-block;
  padding: 0.4rem 0.9rem;
  border: 1px solid var(--line);
  border-radius: 4px;
}
.pending {
  display: flex;
  gap: 0.75rem;
  align-items: center;
  flex-wrap: wrap;
}
.turn {
  padding: 0.75rem 0;
  border-bottom: 1px solid var(--line);
  max-width: 68ch;
  display: grid;
  gap: 0.6rem;
}
.who {
  margin: 0;
  font-family: var(--display);
  font-weight: 600;
  font-size: 0.85rem;
  color: var(--muted);
}
.said {
  margin: 0.2rem 0 0.4rem;
  padding-left: 0.8rem;
  border-left: 3px solid var(--verdigris);
  white-space: pre-wrap;
}
.you .said {
  border-left-color: var(--line);
}
</style>
