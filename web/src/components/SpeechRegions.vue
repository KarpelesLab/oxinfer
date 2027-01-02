<script setup>
import { computed, inject, onBeforeUnmount, onDeactivated, ref, shallowRef, watch } from 'vue';
import { modelsOf, saveBlob, store } from '../lib/native.js';
import { mediaUrl, releaseUrl } from '../lib/files.js';
import { intervalsPath, probabilityPath, readProbabilities, regionExport, regionName } from '../lib/speechRegions.js';
import { timeLabel } from '../lib/timings.js';
import { wavInfo, wavSection } from '../lib/wav.js';
import OpenWith from './OpenWith.vue';

const props = defineProps({ data: { type: Object, required: true }, player: Object, file: Object, busy: Boolean });
const emit = defineEmits(['request']);
const openFile = inject('openFile');
const page = ref(0);
const pageSize = 32;
const focus = ref(0);
const series = shallowRef(null);
const error = ref('');
const loading = ref('');
const info = shallowRef(null);
const tracks = shallowRef([]);
const area = ref(null);
const playing = ref(null);
const bars = computed(() => probabilityPath(series.value, props.data.duration, props.data.step));
const spans = computed(() => intervalsPath(props.data.rows, props.data.duration, !!bars.value));
const score = computed(() => {
  if (!series.value?.length || !props.data.step) return null;
  const i = Math.min(series.value.length - 1, Math.floor(focus.value / props.data.step));
  return series.value[i];
});
const covered = computed(() => {
  let until = 0, total = 0;
  for (const { start, end } of props.data.rows) {
    total += Math.max(0, end - Math.max(start, until));
    until = Math.max(until, end);
  }
  return total;
});
const transcribers = computed(() => modelsOf('transcription').filter(m =>
  !m.capabilities?.includes('emotion-recognition') || m.capabilities.includes('speech-to-text')));
const target = computed(() => transcribers.value.find(m => m.id === store.chosen.transcription) || transcribers.value[0]);
const clips = computed(() => tracks.value.filter(t => t.file));
const partial = computed(() => props.data.total > props.data.rows.length);
const start = computed(() => props.data.offset + page.value);
let request, timer;

watch(() => props.file, async (file, _, cleanup) => {
  let current = true;
  cleanup(() => { current = false; });
  info.value = null;
  if (file instanceof Blob) {
    const details = await wavInfo(file).catch(() => null);
    if (current) info.value = details;
  }
}, { immediate: true });
watch(() => props.data, data => {
  stop();
  page.value = Math.max(0, (data.clipOffset ?? data.offset) - data.offset);
  if (page.value >= data.rows.length) page.value = 0;
  focus.value = props.player?.currentTime || 0;
  series.value = data.series;
  error.value = '';
}, { immediate: true });
watch([page, info, () => props.data], (_, __, cleanup) => {
  const rows = props.data.rows.slice(page.value, page.value + pageSize);
  const items = rows.map(row => {
    let file = row.file;
    const name = regionName(row.index);
    // A local WAV can provide original-quality clips with no second
    // upload or new server request, even outside the server's clip page.
    if (!file && !row.error && info.value) {
      try {
        file = wavSection(props.file, info.value, row.start, Math.min(row.end, info.value.duration)).file;
      } catch {
        // Very short intervals may not cover a complete input frame.
      }
    }
    return { ...row, file, name, url: file && mediaUrl(file), local: file && !row.file };
  });
  tracks.value = items;
  cleanup(() => items.forEach(t => releaseUrl(t.url)));
}, { immediate: true });

function clearStop() {
  clearTimeout(timer);
  playing.value = null;
}
function stop() {
  request?.abort();
  loading.value = '';
  clearStop();
  props.player?.pause();
  for (const clip of area.value?.querySelectorAll('audio') || []) clip.pause();
}
onBeforeUnmount(stop);
onDeactivated(stop);
function follow() {
  const audio = props.player;
  if (!audio) return;
  focus.value = audio.currentTime;
  clearTimeout(timer);
  if (!playing.value || audio.paused) return;
  const left = playing.value.end - audio.currentTime;
  if (left <= .005) {
    clearStop();
    audio.pause();
  } else timer = setTimeout(follow, Math.max(10, left * 1000 / (audio.playbackRate || 1)));
}
watch(() => props.player, (audio, _, cleanup) => {
  if (!audio) return;
  audio.addEventListener('timeupdate', follow);
  audio.addEventListener('pause', clearStop);
  cleanup(() => {
    audio.removeEventListener('timeupdate', follow);
    audio.removeEventListener('pause', clearStop);
    clearStop();
  });
}, { immediate: true });
async function play(row) {
  const audio = props.player;
  if (!audio) return;
  if (playing.value?.index === row.index) {
    clearStop();
    audio.pause();
    return;
  }
  error.value = '';
  try {
    audio.currentTime = row.start;
    playing.value = row;
    await audio.play();
    follow();
  } catch (e) {
    if (e.name !== 'AbortError') error.value = 'Could not play this recording. Try downloading the clip.';
  }
}
function solo(event) {
  for (const clip of area.value.querySelectorAll('audio')) if (clip !== event.target) clip.pause();
}
function seek(value) {
  clearStop();
  focus.value = Number(value);
  if (props.player) props.player.currentTime = focus.value;
  const i = props.data.rows.findIndex(r => r.end >= focus.value);
  if (i >= 0 && (i < page.value || i >= page.value + pageSize)) page.value = Math.floor(i / pageSize) * pageSize;
}
function save(format) {
  saveBlob(regionExport(props.data, format, series.value), 'speech-regions.' + format);
}
async function act(status, operation) {
  if (loading.value) return;
  error.value = '';
  loading.value = status;
  request = new AbortController();
  const { signal } = request;
  try {
    await operation(signal);
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) loading.value = '';
  }
}
function loadSeries() {
  act('Loading probabilities…', async signal => {
    const bytes = await store.api.files.bytes(props.data.seriesFile, signal);
    signal.throwIfAborted();
    series.value = readProbabilities(JSON.parse(new TextDecoder().decode(bytes)));
  });
}
function sendClips() {
  const model = target.value;
  const items = clips.value;
  if (!model || store.running.transcription) return;
  act('Preparing clips…', async signal => {
    const recordings = [];
    for (const { file, name } of items) {
      const value = file.file_id ? await store.api.files.reuse(file, signal) : new File([file], name, { type: 'audio/wav' });
      recordings.push(value);
    }
    signal.throwIfAborted();
    if (items !== clips.value || model.id !== target.value?.id) return;
    openFile({ route: { model, kind: 'transcription', target: 'transcription' }, recordings });
  });
}
</script>

<template>
  <section class="regions" ref="area" aria-label="Detected speech">
    <h2>{{ data.total }} {{ data.total === 1 ? 'region' : 'regions' }}</h2>
    <p class="hint" role="status">
      {{ covered.toFixed(2) }} s covered{{ partial ? ' on this page' : '' }} · {{ data.duration.toFixed(2) }} s recording
      <template v-if="Number.isFinite(data.seconds)"> · analyzed in {{ data.seconds.toFixed(2) }} s</template>
    </p>
    <p v-if="partial" class="hint">The timeline and exports cover regions {{ data.offset + 1 }}–{{ data.offset + data.rows.length }}.</p>
    <div v-if="data.duration" class="timeline">
      <svg viewBox="0 0 960 80" preserveAspectRatio="none" aria-hidden="true">
        <path v-if="bars" :d="bars" fill="var(--verdigris)" />
        <path :d="spans" fill="var(--verdigris-deep)" />
      </svg>
      <div class="mark" :style="{ left: Math.min(100, focus / data.duration * 100) + '%' }" />
      <input type="range" aria-label="Speech timeline" min="0" :max="data.duration" :value="focus" step="0.01"
        :aria-valuetext="timeLabel(focus)" @input="seek($event.target.value)" />
    </div>
    <p v-if="data.duration" class="hint">Speech intervals · {{ timeLabel(focus) }} / {{ timeLabel(data.duration) }}
      <template v-if="score != null"> · Speech probability {{ (100 * score).toFixed(1) }}%</template>
    </p>
    <div class="row-actions wrap">
      <button type="button" class="link" @click="save('csv')">Save regions (CSV)</button>
      <button type="button" class="link" @click="save('json')">Save timings (JSON)</button>
      <button v-if="data.seriesFile && !series" type="button" class="link" @click="loadSeries" :disabled="!!loading">Show probabilities</button>
    </div>
    <p v-if="data.seriesError" class="error">{{ data.seriesError }}</p>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <p v-if="!data.rows.length" class="hint">No speech detected. Try a lower threshold or shorter minimum speech duration.</p>

    <div class="row-actions wrap" v-if="data.rows.length > pageSize || page">
      <button type="button" class="quiet" :disabled="!page" @click="page = Math.max(0, page - pageSize)">Previous regions</button>
      <span>{{ start + 1 }}–{{ start + tracks.length }} of {{ data.total }}</span>
      <button type="button" class="quiet" :disabled="page + pageSize >= data.rows.length" @click="page += pageSize">Next regions</button>
    </div>
    <div v-if="file && (partial || data.nextClip != null)" class="row-actions wrap">
      <button v-if="data.offset" type="button" class="quiet" @click="emit('request', { previous: true })" :disabled="busy">Analyze previous page</button>
      <button v-if="data.next != null" type="button" class="quiet" @click="emit('request', { offset: data.next })" :disabled="busy">Analyze next page</button>
      <button v-if="data.nextClip != null" type="button" class="quiet" @click="emit('request', { clip: data.nextClip })" :disabled="busy">Request next clips</button>
      <p class="hint">Each request reruns analysis on the same input with the original settings.</p>
    </div>
    <p v-if="tracks.some(t => t.local)" class="hint">Local clips come from the original WAV. Saving them uses no server request.</p>
    <button v-if="clips.length && target" type="button" class="quiet" @click="sendClips" :disabled="!!loading || !!store.running.transcription">
      Open {{ clips.length }} {{ clips.length === 1 ? 'clip' : 'clips' }} in Transcribe
    </button>
    <p v-if="loading" role="status" class="hint">{{ loading }}</p>
    <article v-for="t in tracks" :key="t.index" :class="{ active: playing?.index === t.index }">
      <div class="row-actions wrap">
        <strong>#{{ t.index + 1 }}</strong>
        <button v-if="player" type="button" class="link" @click="play(t)" :aria-label="(playing?.index === t.index ? 'Pause' : 'Play') + ' region ' + (t.index + 1)">
          {{ playing?.index === t.index ? 'Pause' : 'Play' }}
        </button>
        <span>{{ timeLabel(t.start) }} – {{ timeLabel(t.end) }}</span>
        <span class="length">{{ (t.end - t.start).toFixed(2) }} s</span>
      </div>
      <p v-if="t.error" class="error">{{ t.error }}</p>
      <template v-if="t.file">
        <audio v-if="!player" :src="t.url" controls preload="none" @play="solo" :aria-label="'Clip ' + (t.index + 1)" />
        <div class="row-actions wrap">
          <a class="link" :href="t.url" :download="t.name" referrerpolicy="no-referrer">Save {{ t.local ? 'local ' : '' }}clip {{ t.index + 1 }}</a>
          <OpenWith :file="t.file" :name="t.name" from="vad" />
        </div>
      </template>
    </article>
  </section>
</template>

<style scoped>
.regions { min-width: 0; overflow-wrap: anywhere; }
.timeline { margin-top: .9rem; position: relative; border-radius: .45rem; background: var(--surface); border: 1px solid var(--line); overflow: hidden; }
.timeline:focus-within { outline: 2px solid var(--verdigris-deep); }
.timeline svg { width: 100%; height: 5rem; display: block; }
.timeline input { position: absolute; inset: 0; margin: 0; width: 100%; height: 100%; opacity: 0; cursor: ew-resize; }
.mark { position: absolute; top: 0; height: 100%; border-right: 2px solid var(--copper); }
.row-actions { align-items: center; margin: .55rem 0; }
article { border-bottom: 1px solid var(--line); padding: .25rem .5rem; font-variant-numeric: tabular-nums; }
.active { background: var(--surface); box-shadow: inset .2rem 0 var(--verdigris); }
.length { color: var(--muted); margin-left: auto; }
audio { max-width: 100%; }
</style>
