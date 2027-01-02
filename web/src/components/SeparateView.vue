<script setup>
import { computed, onBeforeUnmount, onDeactivated, ref, shallowRef, watch } from 'vue';
import FileSource from './FileSource.vue';
import MediaJobOption from './MediaJobOption.vue';
import ModelPicker from './ModelPicker.vue';
import OpenWith from './OpenWith.vue';
import SettingsPanel from './SettingsPanel.vue';
import WavSection from './WavSection.vue';
import { expired, mediaUrl, releaseUrl } from '../lib/files.js';
import { fmtBytes, modelsOf, store } from '../lib/native.js';
import { estimateSeparation, separationForm, separationResult, stemLabel } from '../lib/separation.js';

const emit = defineEmits(['manage', 'busy']);
const model = computed({ get: () => store.chosen.separation || '', set: v => (store.chosen.separation = v) });
const info = computed(() => modelsOf('separation').find(m => m.id === model.value));
const sources = computed(() => {
  const m = info.value;
  if (m?.sources?.length) return m.sources;
  const standard = ['drums', 'bass', 'other', 'vocals'];
  return /htdemucs[_-]6s|5c90dfd2/i.test([m?.source, m?.id].join(' ')) ? [...standard, 'guitar', 'piano'] : standard;
});
const limit = computed(() => info.value?.segment || 7.8);
const input = shallowRef(null);
const selectedAudio = shallowRef(null);
const file = computed(() => selectedAudio.value?.file);
const duration = ref(0);
const source = ref(null);
const output = ref('all');
const selected = ref([]);
const solo = ref('');
const pcm16 = ref(false);
const clip = ref('rescale');
const shifts = ref(0);
const split = ref(true);
const segment = ref('');
const overlap = ref(0.25);
const options = computed(() => ({
  stems: output.value === 'some' ? selected.value : undefined,
  two_stems: output.value === 'pair' ? solo.value : undefined,
  shifts: shifts.value, split: split.value,
  segment: split.value ? segment.value : undefined,
  overlap: split.value ? overlap.value : undefined,
  pcm16: pcm16.value, clip_mode: pcm16.value ? clip.value : undefined,
}));
const count = computed(() => output.value === 'all' ? sources.value.length : output.value === 'pair' ? 2 : selected.value.length);
const seconds = computed(() => selectedAudio.value?.duration || duration.value);
const estimate = computed(() => estimateSeparation(seconds.value, count.value, options.value, info.value));
const reduceSize = computed(() => {
  const choices = [];
  if (!pcm16.value) choices.push('16-bit PCM');
  if (count.value > 1) choices.push('fewer stems');
  choices.push('a shorter recording');
  return new Intl.ListFormat('en', { type: 'disjunction' }).format(choices);
});
const issue = computed(() => {
  const f = file.value;
  const rate = selectedAudio.value?.rate;
  if (rate && (rate < 4000 || rate > 384000)) return 'Choose a recording at 4 to 384 kHz.';
  if (seconds.value > 600) return 'Choose up to 10 minutes of audio.';
  if (f && !f.file_id && f.size === 0) return 'Choose a nonempty recording.';
  if (f?.file_id && expired(f)) return 'This recording has expired. Upload it again.';
  if (f && !f.file_id && store.api.files.maxBytes && f.size > store.api.files.maxBytes) {
    return 'Choose a recording under the upload limit of ' + fmtBytes(store.api.files.maxBytes) + '.';
  }
  if (!count.value) return 'Choose at least one stem.';
  if (split.value) {
    if (segment.value !== '' && !(segment.value >= .25 && segment.value <= limit.value)) {
      return 'Choose a segment length from 0.25 to ' + limit.value + ' seconds.';
    }
    if (overlap.value === '' || overlap.value < 0 || overlap.value > .9) return 'Overlap must be between 0 and 0.9.';
  } else if (estimate.value?.tooLong) return 'Enable splitting to fit the recording and shifts into ' + limit.value + ' seconds.';
  if (!Number.isInteger(shifts.value) || shifts.value < 0 || shifts.value > 10) return 'Choose a whole number of shifts from 0 to 10.';
  if (estimate.value?.bytes > 256 * 1024 * 1024) return 'This exceeds the 256 MiB output limit. Choose ' + reduceSize.value + '.';
  if (estimate.value?.passes > 4096) return 'This exceeds 4,096 segments. Try a longer segment, less overlap or fewer shifts.';
  return '';
});
const request = shallowRef(null);
const stage = ref('');
const error = ref('');
const background = ref(null);
const result = shallowRef(null);
const ready = computed(() => !!model.value && !!file.value && !request.value && !issue.value && background.value?.ready !== false);

// Just one audio element. Listen at the same playhead across stems without
// preloading an entire recording for every track or decoding a mix in JS.
const player = ref(null);
const playing = ref(0);
const tracks = shallowRef([]);
const original = ref('');
const playbackError = ref('');
let seek = 0;
function preview(url, index) {
  const audio = player.value;
  if (!audio) return;
  playbackError.value = '';
  if (index !== playing.value) {
    seek = audio.ended ? 0 : audio.currentTime || seek;
    playing.value = index;
    audio.src = url;
  }
  audio.play().catch(e => {
    if (e.name !== 'AbortError' && playing.value === index) playbackError.value = 'This browser could not play the recording. Download the WAV to listen locally.';
  });
}
function metadata(event) {
  const audio = event.target;
  if (!playing.value && Number.isFinite(audio.duration)) duration.value = audio.duration;
  if (seek && seek < audio.duration) audio.currentTime = seek;
  seek = 0;
}
function pause() {
  player.value?.pause();
}
onDeactivated(pause);
watch(file, (f, _, cleanup) => {
  duration.value = playing.value = seek = 0;
  playbackError.value = '';
  if (!f) return;
  const url = mediaUrl(f);
  original.value = url;
  cleanup(() => releaseUrl(url));
});
watch(result, (value, _, cleanup) => {
  if (playing.value && player.value) {
    pause();
    player.value.src = original.value;
    playing.value = seek = 0;
  }
  const clips = value?.tracks.map(t => ({ ...t, url: mediaUrl(t.file) })) || [];
  tracks.value = clips;
  cleanup(() => clips.forEach(c => releaseUrl(c.url)));
});
function cancel() {
  request.value?.abort();
  finish();
}
function clear() {
  cancel();
  background.value?.detach();
  error.value = '';
  result.value = null;
}
watch([model, file], clear);
watch(model, () => {
  output.value = 'all';
  selected.value = [];
  segment.value = '';
});
watch(sources, list => {
  if (!list.includes(solo.value)) solo.value = list.includes('vocals') ? 'vocals' : list[0];
  if (selected.value.some(s => !list.includes(s))) selected.value = selected.value.filter(s => list.includes(s));
}, { immediate: true });
watch(request, value => emit('busy', !!value));
onBeforeUnmount(clear);

async function run() {
  if (!ready.value) return;
  const api = store.api;
  const recording = file.value;
  const settings = options.value;
  const inBackground = background.value?.enabled;
  error.value = '';
  background.value?.detach();
  request.value = new AbortController();
  const { signal } = request.value;
  try {
    stage.value = 'Uploading ' + recording.name + '…';
    const id = await api.files.input(recording, signal);
    signal.throwIfAborted();
    const body = separationForm(api, model.value, id ? { file_id: id } : recording, settings);
    const receive = data => {
      if (signal.aborted) return;
      result.value = { ...separationResult(api, data, recording.name), pcm16: settings.pcm16 };
    };
    if (inBackground) {
      stage.value = 'Submitting separation job…';
      await background.value.submit(body, signal, receive);
    } else {
      stage.value = 'Separating stems…';
      const response = await api.raw('v1/audio/separations', { method: 'POST', body, signal });
      receive(await response.json());
    }
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) finish();
  }
}
function finish() {
  request.value = null;
  stage.value = '';
}
function pick(f) {
  if (input.value === f) return;
  source.value?.cancel();
  selectedAudio.value = null;
  input.value = f;
}
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <ModelPicker v-model="model" kind="separation" title="Source separation model" @manage="emit('manage')" />
      <section>
        <h2>Separation settings</h2>
        <form id="separate" @submit.prevent="run">
          <label class="block">WAV format
            <select v-model="pcm16" class="field">
              <option :value="false">32-bit float</option>
              <option :value="true">16-bit PCM</option>
            </select>
          </label>
          <label v-if="pcm16" class="block">Clipping
            <select v-model="clip" class="field">
              <option value="rescale">Rescale the whole stem</option>
              <option value="clamp">Clamp peaks</option>
              <option value="none">No adjustment</option>
            </select>
          </label>
          <p class="hint">16-bit PCM halves the output size. Rescaling reduces the volume of stems that would clip.</p>
          <label class="inline">Shifts <input class="num" v-model.number="shifts" type="number" min="0" max="10" required /></label>
          <p class="hint">Zero runs once without shifting. Higher values average one pass per shift.</p>
          <label class="inline"><input type="checkbox" v-model="split" /> Split long recordings</label>
          <template v-if="split">
            <label class="inline">Segment (s) <input class="num" type="number" min="0.25" :max="limit" step="any" :placeholder="String(limit)" v-model.number="segment" /></label>
            <label class="inline">Overlap <input class="num" type="number" min="0" max="0.9" step="any" v-model.number="overlap" required /></label>
            <p class="hint">The default overlap is 0.25 (25%). Higher values blend longer sections and take more time.</p>
          </template>
          <p class="hint" v-else>The complete recording must fit within {{ limit }} seconds.</p>
        </form>
      </section>
    </SettingsPanel>
    <section class="pane" aria-label="Source separation">
      <div class="stack">
        <h2>Separate music into stems</h2>
        <p v-if="!model" class="hint">Choose htdemucs for four stems or htdemucs_6s to include guitar and piano.</p>
        <div class="row-actions wrap">
          <label class="quiet as-button">{{ input ? 'Change recording…' : 'Choose recording…' }}
            <input type="file" class="sr-only" aria-label="Audio file" :accept="store.info?.features?.media ? 'audio/*' : 'audio/wav,.wav'"
              @change="pick($event.target.files[0]); $event.target.value = ''" />
          </label>
          <FileSource ref="source" target="separation" accept="audio" @pick="pick" />
        </div>
        <p v-if="!input" class="hint">Choose {{ store.info?.features?.media ? 'a recording such as WAV or FLAC' : 'a WAV recording' }}. Separate up to 10 minutes at once. Select a range from a longer local WAV.</p>
        <div v-if="input" class="row-actions wrap">
          <span>{{ input.name }}<template v-if="input.size"> · {{ fmtBytes(input.size) }}</template></span>
          <button type="button" class="link" @click="pick(null)">Remove recording</button>
        </div>
        <WavSection v-if="input" :input="input" @selection="selectedAudio = $event" />
        <label class="block">Output tracks
          <select class="field" v-model="output">
            <option value="all">All {{ sources.length }} stems</option>
            <option value="pair">One stem and the rest of the mix</option>
            <option value="some">Selected stems</option>
          </select>
        </label>
        <label v-if="output === 'pair'" class="inline">Stem
          <select v-model="solo"><option v-for="s of sources" :key="s" :value="s">{{ stemLabel(s) }}</option></select>
        </label>
        <div v-else-if="output === 'some'" class="row-actions wrap">
          <label v-for="s of sources" :key="s" class="inline"><input type="checkbox" v-model="selected" :value="s" /> {{ stemLabel(s) }}</label>
        </div>
        <p v-else class="hint">{{ sources.map(stemLabel).join(' · ') }}</p>
        <p v-if="estimate" class="plain">About {{ fmtBytes(estimate.bytes) }} total · {{ pcm16 ? '16-bit PCM' : '32-bit float' }} WAV</p>
        <MediaJobOption v-if="store.api.files.enabled" ref="background" endpoint="v1/audio/separations" :model="model" :disabled="!!request" />
        <div class="row-actions wrap">
          <button type="submit" class="primary" form="separate" :disabled="!ready">Separate stems</button>
          <button type="button" v-if="request" class="link" @click="cancel">Cancel</button>
          <span v-if="stage" role="status">{{ stage }}</span>
        </div>
        <p v-if="issue || error" role="alert" class="error">{{ issue || error }}</p>
        <div v-if="file" class="listen">
          <h2>{{ result ? 'Latest separation' : 'Original recording' }}</h2>
          <p v-if="result" class="hint" role="status">{{ tracks.length }} tracks · {{ result.rate / 1000 }} kHz · {{ result.channels === 2 ? 'stereo' : result.channels + ' channels' }} ·
            {{ result.pcm16 ? '16-bit PCM' : '32-bit float' }} WAV<template v-if="Number.isFinite(result.seconds)"> · processed in {{ result.seconds.toFixed(2) }} s</template>
            <template v-if="result.duration && result.seconds > 0"> · {{ (result.duration / result.seconds).toFixed(1) }}× realtime</template>
          </p>
          <audio ref="player" :src="original" controls :preload="file.file_id ? 'none' : 'metadata'" @loadedmetadata="metadata"
            :aria-label="tracks[playing - 1]?.label || 'Original recording'" />
          <p v-if="playbackError" class="error" role="alert">{{ playbackError }}</p>
          <template v-if="result">
            <p class="hint">Switch tracks to listen from the same position.</p>
            <button type="button" class="quiet" :aria-pressed="playing === 0" @click="preview(original, 0)">Original</button>
            <div class="track" v-for="(track, i) of tracks" :key="track.url">
              <button type="button" class="quiet" :aria-pressed="playing === i + 1" @click="preview(track.url, i + 1)">{{ track.label }}</button>
              <a class="link" :href="track.url" :download="track.name" referrerpolicy="no-referrer" :aria-label="'Download ' + track.label + ' WAV'">Download WAV</a>
              <OpenWith :file="track.file" :name="track.name" from="separation" />
            </div>
          </template>
        </div>
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack { overflow-wrap: anywhere; }
.row-actions { align-items: center; }
.listen { padding: 1rem; background: var(--surface); border: 1px solid var(--line); border-radius: .8rem; min-width: 0; }
audio { width: 100%; display: block; margin-top: .5rem; }
.listen .quiet { min-width: 7rem; margin-top: 0; }
.listen > .quiet { margin-top: .65rem; }
.track { display: flex; flex-wrap: wrap; align-items: center; gap: .6rem 1rem; margin-top: .6rem; padding-top: .6rem; border-top: 1px solid var(--line); }
button[aria-pressed=true] { background: var(--verdigris-deep); color: var(--surface); }
</style>
