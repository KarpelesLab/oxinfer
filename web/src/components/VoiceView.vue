<script setup>
import SettingsPanel from './SettingsPanel.vue';
// Voice chat on the native backend: a recording (or typed text, for LFM3-Omni) in, the model's
// spoken answer out, through /v1/chat/completions with modalities ["text", "audio"]. LFM3-Omni
// answers in text and speech; Haru listens to the recording as a live conversation and answers
// in speech (in the voice of a reference clip, when one is given).
import { computed, onUnmounted, ref } from 'vue';
import { store, modelsOf } from '../lib/native.js';
import FileSource from './FileSource.vue';
import { mediaUrl, releaseUrl } from '../lib/files.js';
import { startRecording, toWav, wavResult } from '../lib/audio.js';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage']);

const model = computed({ get: () => store.chosen.voice || '', set: (v) => (store.chosen.voice = v) });
const family = computed(() => modelsOf('voice').find((m) => m.id === model.value)?.audio_out || '');
const text = ref('');
const system = ref('');
const reference = ref(null); // { blob, name }
const maxReply = ref('');
const seed = ref('');
const recording = ref(null);
const recSecs = ref(0);
let recTimer = null;
const pending = ref(null); // { blob, url, name }: the recording to send
const working = ref(false);
const error = ref('');
const turns = ref([]); // { user: {text, url}, reply: {text, url, secs, duration} }

async function record() {
  error.value = '';
  try {
    recording.value = await startRecording();
    const t0 = performance.now();
    recSecs.value = 0;
    recTimer = setInterval(() => (recSecs.value = (performance.now() - t0) / 1e3), 200);
  } catch (e) {
    error.value = e.message || String(e);
  }
}

async function stopRecording() {
  clearInterval(recTimer);
  const r = recording.value;
  recording.value = null;
  try {
    setPending(await r.stop(), 'recording.wav');
  } catch (e) {
    error.value = `The recording could not be read (${e.message || e}).`;
  }
}

function setPending(blob, name) {
  releaseUrl(pending.value?.url);
  pending.value = blob ? { blob, name, url: mediaUrl(blob) } : null;
}

async function onFile(e) {
  const f = e.target.files?.[0];
  e.target.value = '';
  if (!f) return;
  try {
    setPending(await toWav(f, 24000), f.name);
  } catch (err) {
    error.value = `${f.name} could not be decoded (${err.message || err}).`;
  }
}

async function onReference(e) {
  const f = e.target.files?.[0];
  e.target.value = '';
  if (!f) return;
  try {
    reference.value = { blob: await toWav(f, 24000), name: f.name };
  } catch (err) {
    error.value = `${f.name} could not be decoded (${err.message || err}).`;
  }
}

let controller;

const canSend = computed(() => model.value && !working.value && !recording.value && (pending.value || (family.value === 'lfm3_omni' && text.value.trim())));

async function send() {
  if (!canSend.value) return;
  error.value = '';
  working.value = true;
  const t0 = performance.now();
  const user = { text: text.value.trim(), url: pending.value?.url || '' };
  const body = { model: model.value, modalities: ['text', 'audio'], audio: { format: 'wav' }, messages: [] };
  const files = store.api.files;
  if (files.reference()) body.file_mode = 'reference';
  if (system.value.trim()) body.messages.push({ role: 'system', content: system.value.trim() });
  if (Number.isFinite(seed.value)) body.seed = seed.value;
  const haru = family.value === 'haru';
  if (haru && Number.isFinite(maxReply.value)) body.max_reply_seconds = maxReply.value;
  controller = new AbortController();
  const { signal } = controller;
  try {
    const content = [];
    if (pending.value) {
      const value = await files.dataUrl(pending.value.blob, signal, 'recording.wav');
      if (value.startsWith('file-')) content.push({ type: 'input_audio', file_id: value });
      else content.push({ type: 'input_audio', input_audio: { data: value.split(',')[1], format: 'wav' } });
    }
    if (user.text && !haru) content.push({ type: 'text', text: user.text });
    body.messages.push({ role: 'user', content });
    if (haru && reference.value) body.audio.voice_reference = await files.dataUrl(reference.value.blob, signal, 'voice.wav');
    const r = await store.api.post('v1/chat/completions', body, { signal });
    if (signal.aborted) return;
    const message = r.choices?.[0]?.message;
    const a = message?.audio;
    const url = mediaUrl(wavResult(files, a, 'reply.wav'));
    turns.value.unshift({ model: body.model, user, reply: { text: a.transcript || message.content || '', url, secs: (performance.now() - t0) / 1e3, duration: a.duration || 0 } });
    pending.value = null; // its URL stays with the turn
    text.value = '';
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    working.value = false;
    controller = null;
  }
}

onUnmounted(() => {
  controller?.abort();
  releaseUrl(pending.value?.url);
  clearInterval(recTimer);
  recording.value?.cancel();
  for (const t of turns.value) {
    releaseUrl(t.user.url);
    releaseUrl(t.reply.url);
  }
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
            <input type="file" accept="audio/*" @change="onReference" />
          </label>
          <FileSource v-if="!working" accept="audio" label="Reuse voice reference" @pick="reference = { blob: $event, name: $event.name }" />
          <p class="hint">{{ reference ? `Speaking as ${reference.name}.` : 'A clip of the voice Haru should speak with (optional).' }}
            <button v-if="reference" type="button" class="link" @click="reference = null">Remove</button></p>
          <label class="inline">Longest answer (s) <input v-model="maxReply" class="num" type="number" min="1" max="60" placeholder="12" /></label>
        </template>
        <label class="inline">Seed <input v-model="seed" class="num" type="number" min="0" placeholder="random" /></label>
      </section>
    </SettingsPanel>

    <section class="pane" aria-label="Voice chat">
      <div class="stack">
        <h2>Say something</h2>
        <div class="row">
          <button v-if="!recording" type="button" class="quiet" :disabled="working" @click="record">Record</button>
          <button v-else type="button" class="primary rec" @click="stopRecording">Stop recording ({{ recSecs.toFixed(0) }} s)</button>
          <label class="quiet file">Choose a file <input type="file" accept="audio/*,video/*" :disabled="working" data-testid="voice-file" @change="onFile" /></label>
        </div>
        <FileSource v-if="!working" accept="audio" target="voice" label="Reuse recording" @pick="setPending($event, $event.name)" />
        <div v-if="pending" class="pending">
          <audio :src="pending.url" controls class="player"></audio>
          <span class="hint">{{ pending.name }} <button type="button" class="link" :disabled="working" @click="setPending(null)">Remove</button></span>
        </div>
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
        </div>
        <p v-if="!model" class="hint">Set up a model that answers in speech first: LiquidAI/LFM3-Omni-2B or higurashi-ai/Haru-4B.</p>
        <p v-if="family === 'haru'" class="hint">Haru hears the recording as a live conversation, then answers in speech.</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
        <p v-if="working" class="working" role="status">The model is listening and answering…</p>
        <p v-if="!turns.length && !working" class="empty">Record a question or choose a recording, then press Send.</p>

        <ul class="plain turns">
          <li v-for="(t, i) in turns" :key="t.reply.url" class="turn">
            <div class="you">
              <p class="who">You</p>
              <p v-if="t.user.text" class="said">{{ t.user.text }}</p>
              <audio v-if="t.user.url" :src="t.user.url" controls class="player"></audio>
            </div>
            <div class="model">
              <p class="who">{{ t.model }}</p>
              <p class="said" data-testid="voice-transcript">{{ t.reply.text || '(no text)' }}</p>
              <audio :src="t.reply.url" controls class="player" :autoplay="i === 0" data-testid="voice-reply"></audio>
              <p class="hint">{{ t.reply.duration.toFixed(1) }} s of audio · {{ t.reply.secs.toFixed(1) }} s to make · <a :href="t.reply.url" :download="`oxinfer-reply-${turns.length - i}.wav`">Download WAV</a></p>
            </div>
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
