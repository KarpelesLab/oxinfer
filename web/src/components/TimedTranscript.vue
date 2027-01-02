<script setup>
import { computed, onDeactivated, ref, watch } from 'vue';
import { saveBlob } from '../lib/native.js';
import { timeLabel, subtitles } from '../lib/timings.js';

const props = defineProps({ result: Object, name: String, player: Object });
const query = ref('');
const byWord = ref(false);
const offset = ref(0);
const position = ref(-1);
const notice = ref('');
const segments = computed(() => props.result.segments || []);
const words = computed(() => props.result.words || []);
const rows = computed(() => byWord.value ? words.value : segments.value);
const pageSize = computed(() => byWord.value ? 150 : 40);
const filtered = computed(() => {
  const q = query.value.trim().toLowerCase();
  if (!q) return rows.value;
  return rows.value.filter(row => (row.word ?? row.text).toLowerCase().includes(q));
});
watch([query, byWord], () => { offset.value = 0; });
const page = computed(() => filtered.value.slice(offset.value, offset.value + pageSize.value));
const active = computed(() => page.value.findIndex(s => s.start <= position.value && s.end > position.value));

watch(() => props.player, (audio, _, cleanup) => {
  if (!audio) return;
  const update = () => { position.value = audio.currentTime; };
  audio.addEventListener('timeupdate', update);
  cleanup(() => audio.removeEventListener('timeupdate', update));
}, { immediate: true });

let selection = 0;
onDeactivated(() => { selection++; });

async function play(row) {
  const audio = props.player;
  if (!audio) return;
  const attempt = ++selection;
  notice.value = '';
  try {
    audio.currentTime = Math.max(0, row.start);
    await audio.play();
  } catch (e) {
    if (selection === attempt && e.name !== 'AbortError') notice.value = 'Could not play this recording. Check the audio source.';
  }
}

function download(format) {
  const stem = props.name.replace(/\.[^.]+$/, '');
  const body = format === 'json' ? JSON.stringify(props.result, null, 2) : subtitles(segments.value, format === 'vtt');
  const type = { vtt: 'text/vtt', srt: 'application/x-subrip', json: 'application/json' }[format];
  saveBlob(new Blob([body], { type }), stem + '.' + format);
}
</script>

<template>
  <div class="timings">
    <div class="row-actions wrap">
      <button type="button" class="link" @click="download('srt')">Save SRT</button>
      <button type="button" class="link" @click="download('vtt')">Save WebVTT</button>
      <button type="button" class="link" @click="download('json')">Save timings (JSON)</button>
    </div>
    <div class="row-actions wrap">
      <input type="search" class="field" v-model="query" aria-label="Find in transcript" placeholder="Find in transcript" />
      <label v-if="words.length" class="inline"><input type="checkbox" v-model="byWord" /> Show words ({{ words.length }})</label>
    </div>
    <div v-if="filtered.length > pageSize" class="row-actions wrap">
      <button type="button" class="link" :disabled="!offset" @click="offset -= pageSize">Previous</button>
      <span class="hint" role="status">{{ offset + 1 }}–{{ offset + page.length }} of {{ filtered.length }}</span>
      <button type="button" class="link" :disabled="offset + pageSize >= filtered.length" @click="offset += pageSize">Next</button>
    </div>
    <p v-if="notice" class="error" role="alert">{{ notice }}</p>
    <p v-if="!page.length" class="hint" role="status">No matches.</p>
    <template v-else>
      <p v-if="player" class="hint">{{ byWord ? 'Select a word' : 'Select a timestamp' }} to play from that point.</p>
      <div v-if="byWord" class="words">
        <template v-for="(w, i) in page" :key="i">
          <button v-if="player" type="button" class="link"
            :aria-current="active === i ? 'time' : null" :title="timeLabel(w.start) + '–' + timeLabel(w.end)"
            @click="play(w)">{{ w.word }}</button>
          <span v-else :title="timeLabel(w.start) + '–' + timeLabel(w.end)">{{ w.word }}</span>
        </template>
      </div>
      <ol v-else class="plain">
        <li v-for="(s, i) in page" :key="i" :aria-current="active === i ? 'time' : null">
          <button v-if="player" type="button" class="link time" :title="'Play until the end from ' + timeLabel(s.start)"
            @click="play(s)">{{ timeLabel(s.start) }}</button>
          <time v-else class="time">{{ timeLabel(s.start) }}</time>
          <span dir="auto">{{ s.text.trim() }}</span>
        </li>
      </ol>
    </template>
  </div>
</template>

<style scoped>
.timings { max-width: 72ch; overflow-wrap: anywhere; }
.timings > div { margin: 0.6rem 0; }
.field { width: min(100%, 20rem); }
li { display: flex; align-items: baseline; flex-wrap: wrap; gap: 0.2rem 0.75rem; padding: 0.35rem; border-bottom: 1px solid var(--line); }
li span { flex: 1 1 16ch; min-width: 0; }
.time { font-variant-numeric: tabular-nums; font-size: 0.88rem; }
.words { display: flex; flex-wrap: wrap; gap: 0.15rem 0.4rem; }
.words button { max-width: 100%; overflow-wrap: anywhere; }
[aria-current="time"] { background: color-mix(in srgb, var(--verdigris) 15%, transparent); }
</style>
