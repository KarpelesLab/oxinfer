<script setup>
import { computed, onBeforeUnmount, onDeactivated, reactive, ref, shallowRef, watch } from 'vue';
import FileSource from './FileSource.vue';
import MediaJobOption from './MediaJobOption.vue';
import ModelPicker from './ModelPicker.vue';
import SettingsPanel from './SettingsPanel.vue';
import SpeechRegions from './SpeechRegions.vue';
import WavSection from './WavSection.vue';
import { expired, mediaUrl, releaseUrl } from '../lib/files.js';
import { fmtBytes, store } from '../lib/native.js';
import { useRecorder } from '../lib/recorder.js';
import { pageLimit, readRegions, regionDefaults, regionForm, regionSettings, regionsPath } from '../lib/speechRegions.js';

const emit = defineEmits(['manage', 'busy']);
const model = computed({ get: () => store.chosen.vad || '', set: v => { store.chosen.vad = v; } });
const receiveVideo = computed(() => store.info?.features?.media);
const input = shallowRef(null);
const selection = shallowRef(null);
const source = ref(null);
const file = computed(() => selection.value?.file);
const url = ref('');
const player = ref(null);
const fields = reactive({ ...regionDefaults });
const first = ref(1);
const settings = computed(() => regionSettings(fields));
const endThreshold = computed(() => Math.max(0, (Number(fields.threshold) || 0) - .15).toFixed(2));
const request = shallowRef(null);
const error = ref('');
const stage = ref('');
const result = shallowRef(null);
const background = ref(null);
const { recording, preparing, recSecs, record, stopRecording, cancel } = useRecorder(error, blob =>
  pick(new File([blob], 'recording.wav', { type: 'audio/wav' })));
const issue = computed(() => {
  if (settings.value.error) return settings.value.error;
  if (fields.clips && (!Number.isSafeInteger(first.value) || first.value < 1)) return 'Choose the first clip by number, starting at 1.';
  if (!file.value) return '';
  if (file.value.file_id && expired(file.value)) return 'The recording has expired. Upload it again.';
  if (file.value.size === 0) return 'Choose a nonempty recording.';
  if (!file.value.file_id && store.api.files.maxBytes && file.value.size > store.api.files.maxBytes) {
    return 'The recording exceeds the upload limit of ' + fmtBytes(store.api.files.maxBytes) + '.';
  }
  if (selection.value.duration > 3600) return 'Choose up to one hour of audio.';
  const rate = selection.value.rate;
  return rate && (rate < 4000 || rate > 384000) ? 'Choose a recording at 4 to 384 kHz.' : '';
});
const ready = computed(() => !!(file.value && model.value && !request.value && !recording.value && !preparing.value &&
  !issue.value && background.value?.ready !== false));
watch(file, (f, _, cleanup) => {
  url.value = '';
  if (!f) return;
  const u = mediaUrl(f);
  url.value = u;
  cleanup(() => releaseUrl(u));
});
function pick(f) {
  if (input.value === f) return;
  cancel();
  source.value?.cancel();
  selection.value = null;
  input.value = f;
}
function reset() {
  Object.assign(fields, regionDefaults);
  first.value = 1;
}
function stop() {
  request.value?.abort();
  request.value = null;
  stage.value = '';
}
function clear() {
  stop();
  background.value?.detach();
  error.value = '';
  result.value = null;
  first.value = 1;
}
watch([model, file], clear);
watch(request, current => emit('busy', !!current));
onDeactivated(() => player.value?.pause());
onBeforeUnmount(clear);

function analyze() {
  if (!ready.value) return;
  const options = { ...settings.value.options };
  if (fields.clips && first.value > 1) {
    options.clip_offset = first.value - 1;
    options.offset = Math.floor(options.clip_offset / pageLimit) * pageLimit;
  }
  run(options);
}
function next({ clip, previous, offset }) {
  if (!ready.value || !result.value) return;
  const options = { ...result.value.options };
  options.offset = previous ? Math.max(0, result.value.data.offset - pageLimit) :
    clip != null ? Math.floor(clip / pageLimit) * pageLimit : offset;
  if (options.clips) options.clip_offset = clip ?? options.offset;
  run(options);
}
async function run(options) {
  const api = store.api;
  const recording = file.value;
  const inBackground = background.value?.enabled;
  error.value = '';
  background.value?.detach();
  request.value = new AbortController();
  const { signal } = request.value;
  try {
    stage.value = 'Uploading ' + recording.name + '…';
    const id = await api.files.input(recording, signal);
    signal.throwIfAborted();
    const body = regionForm(api, model.value, id ? { file_id: id } : recording, options);
    const receive = data => {
      if (!signal.aborted) result.value = { data: readRegions(data, api.files), options };
    };
    if (inBackground) {
      stage.value = 'Submitting analysis job…';
      await background.value.submit(body, signal, receive);
    } else {
      stage.value = 'Locating speech…';
      const response = await api.raw(regionsPath, { method: 'POST', body, signal });
      receive(await response.json());
    }
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) {
      stage.value = '';
      request.value = null;
    }
  }
}
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <ModelPicker v-model="model" kind="vad" title="Speech detection model" @manage="emit('manage')" />
      <section>
        <h2>Speech detection</h2>
        <form id="speech-regions" @submit.prevent="analyze">
          <div class="grid">
            <label class="block">Speech threshold<input type="number" class="field" min="0" max="1" step="any" v-model.number="fields.threshold" required /></label>
            <label class="block">End threshold<input type="number" class="field" min="0" max="1" step="any" :placeholder="endThreshold" v-model.number="fields.neg_threshold" /></label>
            <label class="block">Minimum speech (s)<input type="number" class="field" min="0" max="60" step="any" v-model.number="fields.min_speech_duration" required /></label>
            <label class="block">Minimum silence (s)<input type="number" class="field" min="0" max="60" step="any" v-model.number="fields.min_silence_duration" required /></label>
          </div>
          <p class="hint">Raise the speech threshold to ignore more background noise. The end threshold defaults to 0.15 below it.</p>
          <template v-if="fields.mode === 'chunks'">
            <h3>Transcription chunks</h3>
            <label class="inline">Merge gap (s)<input type="number" class="num" min="0" max="10" step="any" v-model.number="fields.merge_gap" required /></label>
            <label class="inline">Padding (s)<input type="number" class="num" min="0" max="10" step="any" v-model.number="fields.pad" required /></label>
            <label class="inline">Maximum length (s)<input type="number" class="num" min="1" max="300" step="any" v-model.number="fields.max_duration" required /></label>
            <p class="hint">Combine nearby speech, include extra audio at either end and split long passages.</p>
          </template>
          <button type="button" class="link reset" @click="reset">Restore defaults</button>
        </form>
      </section>
    </SettingsPanel>
    <section class="pane" aria-label="Voice activity detection">
      <div class="stack">
        <h2>Find speech in a recording</h2>
        <p v-if="!model" class="hint">Choose a voice activity detector such as gigaam:vad.</p>
        <div class="row-actions wrap">
          <label class="quiet as-button">{{ input ? 'Change recording…' : 'Choose recording…' }}
            <input class="sr-only" type="file" aria-label="Recording" :accept="receiveVideo ? 'audio/*,video/*' : 'audio/wav,.wav'"
              @change="pick($event.target.files[0]); $event.target.value = ''" />
          </label>
          <FileSource ref="source" target="vad" :accept="receiveVideo ? 'audio,video' : 'audio'" @pick="pick" />
          <template v-if="preparing">
            <span role="status" class="hint">{{ preparing }}</span>
            <button type="button" class="link" @click="cancel">Cancel recording</button>
          </template>
          <button v-else-if="recording" type="button" class="primary" @click="stopRecording">Stop recording ({{ recSecs.toFixed(0) }} s)</button>
          <button v-else type="button" class="quiet" @click="player?.pause(); record()">Record</button>
        </div>
        <p v-if="!input" class="hint">Choose up to an hour of {{ receiveVideo ? 'audio or video' : 'WAV audio' }}. Split a local WAV into a shorter range before uploading.</p>
        <div v-else class="row-actions wrap">
          <span>{{ input.name }}<template v-if="input.size"> · {{ fmtBytes(input.size) }}</template></span>
          <button type="button" class="link" @click="pick(null)">Remove recording</button>
        </div>
        <WavSection v-if="input" :input="input" @selection="selection = $event" />
        <label class="block">Output
          <select class="field" v-model="fields.mode">
            <option value="speech">Speech intervals</option>
            <option value="chunks">Chunks for transcription</option>
          </select>
        </label>
        <div>
          <label class="inline"><input type="checkbox" v-model="fields.probabilities" /> Include frame probabilities</label>
          <label class="inline"><input type="checkbox" v-model="fields.clips" /> Return 16 kHz mono WAV clips</label>
          <div class="grid" v-if="fields.clips">
            <label class="block">First clip<input type="number" min="1" class="field" v-model.number="first" /></label>
            <label class="block">Clips per request<input type="number" min="1" max="32" class="field" v-model.number="fields.clip_limit" /></label>
          </div>
          <p v-else class="hint">For local PCM WAV files, you can also save intervals from the original without requesting clips.</p>
        </div>
        <MediaJobOption v-if="store.api.files.enabled" ref="background" :endpoint="regionsPath" :model="model" :disabled="!!request" />
        <p v-if="issue || error" class="error" role="alert">{{ issue || error }}</p>
        <div class="row-actions wrap">
          <button type="submit" class="primary" form="speech-regions" :disabled="!ready">Find speech</button>
          <button type="button" v-if="request" class="link" @click="stop">Cancel</button>
          <span v-if="stage" role="status">{{ stage }}</span>
        </div>
        <component v-if="file" :is="file.type?.startsWith('video/') ? 'video' : 'audio'" ref="player"
          :src="url" :preload="file.file_id ? 'none' : 'metadata'" controls playsinline aria-label="Source recording" />
        <SpeechRegions v-if="result" :file="file" :data="result.data" :player="player" :busy="!ready" @request="next" />
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack { overflow-wrap: anywhere; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8rem), 1fr)); gap: 0 .65rem; }
.row-actions { align-items: center; }
.block, .field { min-width: 0; }
.reset { margin-top: .8rem; }
audio, video { display: block; width: 100%; max-height: 35vh; }
h3 { margin: .8rem 0 .4rem; font-size: 1rem; }
</style>
