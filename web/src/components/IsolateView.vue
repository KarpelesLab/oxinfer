<script setup>
import MediaJobOption from './MediaJobOption.vue';
import OpenWith from './OpenWith.vue';
import SettingsPanel from './SettingsPanel.vue';
import FileSource from './FileSource.vue';
import WavSection from './WavSection.vue';
import { LARGE_MEDIA, mediaUrl, releaseUrl } from '../lib/files.js';
import { computed, onBeforeUnmount, onDeactivated, reactive, ref, shallowRef, watch } from 'vue';
import { fmtBytes, modelsOf, store } from '../lib/native.js';
import { isolate, isolationBytes, isolationForm, isolationResult } from '../lib/audio.js';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage', 'busy']);
const model = computed({ get: () => store.chosen.isolation || '', set: (v) => (store.chosen.isolation = v) });
const metadata = computed(() => modelsOf('isolation').find(m => m.id === model.value)?.isolation);
const lookahead = computed(() => metadata.value?.lookahead_choices?.length ? metadata.value.lookahead_choices : [0, 2, 4]);
const source = shallowRef(null);
const selection = shallowRef(null);
const file = computed(() => selection.value?.file);
function pick(value) {
  if (value === source.value) return;
  selection.value = null;
  source.value = value;
}
const input = ref('');
const rate = ref(48000);
const output = ref('both');
const format = ref('wav16');
const responseFormat = computed(() => output.value === 'both' ? 'json' : format.value);
const raw = computed(() => responseFormat.value === 'pcm');
const inputRaw = computed(() => /\.f32$/i.test(file.value?.name || ''));
const inputRate = computed(() => inputRaw.value ? 48000 : selection.value?.rate);
const estimate = computed(() => isolationBytes(inputRaw.value ? file.value.size / (4 * 48000) : selection.value?.duration,
  rate.value || inputRate.value, responseFormat.value));
const large = computed(() => estimate.value >= LARGE_MEDIA);
const tuning = ref('');
const offline = reactive({ chunk_seconds: '', overlap_seconds: '', offline_passes: '' });
const realtime = reactive({ lookahead_frames: '', block_frames: '', cache_frames: '', window_frames: '', crossfade_frames: '' });
const options = computed(() => {
  const fields = tuning.value === 'offline' ? offline : tuning.value === 'streaming' ? realtime : {};
  const o = { output_sample_rate: rate.value, ...fields };
  if (output.value !== 'both') {
    o.output = output.value;
    o.response_format = responseFormat.value;
  }
  if (o.window_frames === 0) delete o.crossfade_frames;
  return o;
});
const invalidFade = computed(() => {
  const { window_frames: window, crossfade_frames: fade } = realtime;
  return tuning.value === 'streaming' && window !== 0 && (fade || 200) >= (window || 600);
});
const request = shallowRef(null);
const error = ref('');
const background = ref(null);
const issue = computed(() => {
  if (metadata.value?.mode && tuning.value && metadata.value.mode !== tuning.value) return 'Choose settings that match the loaded checkpoint.';
  if (invalidFade.value) return 'The crossfade must be shorter than the window.';
  if (file.value?.size === 0 || (inputRaw.value && file.value.size % 4)) return 'Choose a nonempty recording with complete samples.';
  return '';
});
const ready = computed(() => model.value && file.value && !request.value && !issue.value && background.value?.ready !== false);
const result = shallowRef(null);
const tracks = ref([]);
const pane = ref(null);

watch(file, (f, _, cleanup) => {
  input.value = '';
  if (f && !/\.f32$/i.test(f.name)) {
    const url = mediaUrl(f);
    input.value = url;
    cleanup(() => releaseUrl(url));
  }
});
watch(result, (r, _, cleanup) => {
  const base = file.value?.name.replace(/\.[^.]+$/, '') || 'recording';
  const clips = r ? ['voice', 'background'].filter(key => r[key]).map((key) => ({
    label: key === 'voice' ? 'Voice' : 'Background',
    name: base + '-' + key + (r.format === 'pcm' ? '.f32' : '.wav'),
    file: r[key], url: mediaUrl(r[key]),
  })) : [];
  tracks.value = clips;
  cleanup(() => clips.forEach((c) => releaseUrl(c.url)));
});

function clear() {
  background.value?.detach();
  request.value?.abort();
  request.value = null;
  result.value = null;
  error.value = '';
}

watch(model, () => {
  tuning.value = '';
  realtime.lookahead_frames = '';
});
watch([model, file, options], clear);
watch(request, value => emit('busy', !!value));
onDeactivated(() => pane.value?.querySelectorAll('audio').forEach(player => player.pause()));
onBeforeUnmount(clear);

async function run() {
  if (!ready.value) return;
  clear();
  request.value = new AbortController();
  const { signal } = request.value;
  const settings = options.value;
  const api = store.api;
  try {
    if (background.value?.enabled) {
      const body = isolationForm(api, model.value, file.value, settings, large.value);
      await background.value.submit(body, signal, data => { result.value = isolationResult(api, data, settings); });
      return;
    }
    const audio = await isolate(api, model.value, file.value, settings, signal, large.value);
    if (!signal.aborted) result.value = audio;
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) request.value = null;
  }
}

function pauseOthers(event) {
  for (const player of pane.value.querySelectorAll('audio')) {
    if (player !== event.target) player.pause();
  }
}
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <ModelPicker v-model="model" kind="isolation" title="Voice isolation model" @manage="emit('manage')" />
      <section aria-labelledby="iso-settings">
        <h2 id="iso-settings">Settings</h2>
        <form id="isolate-form" @submit.prevent="run">
          <label class="block">Output tracks
            <select v-model="output" class="field">
              <option value="both">Voice and background</option>
              <option value="voice">Voice only</option>
              <option value="background">Background only</option>
            </select>
          </label>
          <label v-if="output !== 'both'" class="block">Audio format
            <select v-model="format" class="field">
              <option value="wav16">16-bit PCM WAV</option>
              <option value="wav">32-bit float WAV</option>
              <option value="pcm">Raw 32-bit float (.f32)</option>
            </select>
          </label>
          <p v-if="raw" class="hint">Raw files contain mono little-endian samples without a header. Note the rate for playback in an editor.</p>
          <p v-else-if="output === 'both'" class="hint">Both tracks use 32-bit float WAV. For smaller downloads choose one track and 16-bit PCM.</p>
          <label class="block">Output sample rate
            <select v-model="rate" class="field">
              <option :value="0">Keep original</option>
              <option v-for="hz in [96000, 48000, 44100, 32000, 24000, 22050, 16000, 8000]" :key="hz" :value="hz">{{ hz / 1000 }} kHz</option>
            </select>
          </label>
          <label class="block">Processing options
            <select v-model="tuning" class="field">
              <option value="">Checkpoint defaults</option>
              <option v-if="metadata?.mode !== 'streaming'" value="offline">Offline settings</option>
              <option v-if="metadata?.mode !== 'offline'" value="streaming">Realtime settings</option>
            </select>
          </label>
          <p v-if="metadata?.mode" class="hint">{{ metadata.mode === 'streaming' ? 'Realtime' : 'Offline' }} checkpoint<template v-if="metadata.sample_rate"> · {{ metadata.sample_rate / 1000 }} kHz</template></p>
          <p v-else class="hint">Choose settings for the loaded checkpoint. Load with <code>mode=streaming</code> for the realtime model.</p>
          <template v-if="tuning === 'offline'">
            <label class="inline">Window (s) <input v-model="offline.chunk_seconds" type="number" class="num" min="0.01" step="any" placeholder="8" /></label>
            <label class="inline">Overlap (s) <input v-model="offline.overlap_seconds" type="number" class="num" min="0" step="any" placeholder="2" /></label>
            <p class="hint">Overlap is capped at half the window.</p>
            <label class="inline">Passes <input v-model="offline.offline_passes" type="number" class="num" min="1" placeholder="1" /></label>
          </template>
          <template v-else-if="tuning === 'streaming'">
            <label class="inline">Look-ahead
              <select v-model="realtime.lookahead_frames">
                <option value="">Default{{ metadata?.default_lookahead != null ? ' · ' + metadata.default_lookahead * 10 + ' ms' : '' }}</option>
                <option v-for="n in lookahead" :key="n" :value="n">{{ n * 10 }} ms</option>
              </select>
            </label>
            <p class="hint">Each frame spans 10 ms. Set the window to 0 to use the whole cache.</p>
            <label class="inline">Block (frames) <input v-model="realtime.block_frames" type="number" class="num" min="1" placeholder="64" /></label>
            <label class="inline">Cache (frames) <input v-model="realtime.cache_frames" type="number" class="num" min="1" :placeholder="metadata?.attention_window_frames || 1200" /></label>
            <label class="inline">Window (frames) <input v-model="realtime.window_frames" type="number" class="num" min="0" placeholder="600" /></label>
            <label v-if="realtime.window_frames !== 0" class="inline">Crossfade (frames) <input v-model="realtime.crossfade_frames" type="number" class="num" min="1" placeholder="200" /></label>
          </template>
        </form>
      </section>
    </SettingsPanel>

    <section ref="pane" class="pane" aria-label="Voice isolation">
      <div class="stack">
        <h2>Separate voice and background</h2>
        <div class="row-actions wrap">
          <label class="quiet as-button">{{ source ? 'Change recording…' : 'Choose recording…' }}
            <input type="file" class="sr-only" aria-label="Audio file" :accept="store.info?.features?.media ? 'audio/*,.f32' : 'audio/wav,.wav,.f32'"
              @change="pick($event.target.files[0]); $event.target.value = ''" />
          </label>
          <FileSource target="isolation" accept="audio" @pick="pick" />
        </div>
        <p class="hint">Raw .f32 input must be mono at 48 kHz, little-endian.</p>
        <div v-if="source" class="row-actions wrap">
          <span>{{ source.name }}</span>
          <button type="button" class="link" @click="pick(null)">Remove recording</button>
        </div>
        <WavSection v-if="source" :input="source" @selection="selection = $event" />
        <audio v-if="input" :src="input" aria-label="Original recording" :preload="file.file_id ? 'none' : 'metadata'" controls @play="pauseOthers" />
        <p v-if="estimate" class="hint">About {{ fmtBytes(estimate) }} of output{{ output === 'both' ? ' across both tracks' : '' }}.</p>
        <MediaJobOption v-if="store.api.files.enabled" ref="background" endpoint="v1/audio/isolations" :model="model" :disabled="!!request" />
        <div class="row">
          <button class="primary" type="submit" form="isolate-form" :disabled="!ready">Isolate voice</button>
          <button v-if="request" class="link" type="button" @click="clear">Cancel</button>
        </div>
        <p v-if="!model" class="hint">Choose a model such as inworld/voice-isolator.</p>
        <p v-if="request" class="status" role="status">Separating voice and background…</p>
        <p v-if="issue || error" class="error" role="alert">{{ issue || error }}</p>
        <template v-if="result">
          <p v-if="result.format" class="status" role="status">
            {{ raw ? 'Raw float32' : result.format === 'wav16' ? '16-bit PCM WAV' : 'Float32 WAV' }} · mono ·
            {{ result.rate || inputRate ? ((result.rate || inputRate) / 1000) + ' kHz' : 'original rate' }}
          </p>
          <p v-else class="status" role="status">{{ result.duration.toFixed(2) }} s · {{ result.rate / 1000 }} kHz · mono float32 WAV · processed in {{ result.seconds.toFixed(2) }} s</p>
          <section v-for="clip in tracks" :key="clip.url">
            <h3>{{ clip.label }}</h3>
            <audio v-if="!raw" :src="clip.url" :aria-label="clip.label" controls preload="none" @play="pauseOthers" />
            <div class="row-actions wrap">
              <a :href="clip.url" :download="clip.name" referrerpolicy="no-referrer" class="link">Download {{ clip.label.toLowerCase() }} {{ raw ? 'float32' : 'WAV' }}</a>
              <span v-if="clip.file.size" class="hint">{{ fmtBytes(clip.file.size) }}</span>
              <OpenWith v-if="!raw" :file="clip.file" :name="clip.name" from="isolation" />
            </div>
          </section>
        </template>
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack { grid-template-columns: minmax(0, 1fr); overflow-wrap: anywhere; }
.row-actions { align-items: center; }
audio { display: block; width: 100%; max-width: 32rem; margin: 0.5rem 0; }
h3 { margin: 0.5rem 0; }
input[type=file] { min-width: 0; max-width: 100%; }
</style>
