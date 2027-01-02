<script>
// The pages of the app, in two levels: an entry of the top row is a page (`mode`) or a group of
// pages (`items`). A page's `mode` is its name in the address (`?mode=NAME`).
export const NAV = [
  { mode: 'models', label: 'Models' },
  { mode: 'chat', label: 'Chat' },
  {
    id: 'create',
    label: 'Create',
    items: [
      { mode: 'image', label: 'Image' },
      { mode: 'video', label: 'Video' },
    ],
  },
  {
    id: 'audio',
    label: 'Audio',
    items: [
      { mode: 'transcribe', label: 'Transcribe' },
      { mode: 'speak', label: 'Speak' },
      { mode: 'voice', label: 'Voice chat' },
      { mode: 'isolate', label: 'Isolate' },
      { mode: 'separate', label: 'Separate' },
      { mode: 'vad', label: 'Speech regions' },
    ],
  },
  {
    id: 'tools',
    label: 'Tools',
    items: [
      { mode: 'files', label: 'Files' },
      { mode: 'jobs', label: 'Media jobs' },
      { mode: 'embed', label: 'Embed' },
      { mode: 'rerank', label: 'Rerank' },
      { mode: 'segment', label: 'Segment' },
      { mode: 'depth', label: 'Depth' },
      { mode: 'ocr', label: 'OCR' },
      { mode: 'computer-use', label: 'Computer use' },
      { mode: 'text', label: 'Text tools' },
      { mode: 'compare', label: 'Compare replies' },
      { mode: 'responses', label: 'Background replies' },
      { mode: 'decide', label: 'Decisions' },
      { mode: 'perturb', label: 'Reports' },
      { mode: 'connect', label: 'Connect apps' },
    ],
  },
  {
    id: 'server',
    label: 'Server',
    items: [
      { mode: 'status', label: 'Status' },
      { mode: 'cluster', label: 'Cluster' },
      { mode: 'learning', label: 'Learning' },
      { mode: 'keys', label: 'API keys' },
    ],
  },
];

/// Every page, in the order of the navigation.
export const ALL_MODES = NAV.flatMap((e) => (e.items ? e.items.map((i) => i.mode) : [e.mode]));
</script>

<script setup>
// The navigation: the top row, and under it the pages of the group the current page is in.
// A group with one page among those available shows as that page (the browser-only site has
// Chat and Image and no group); one with none is left out. A group opens on the page last used
// in it (kept for the session).
import { computed, nextTick, reactive, ref, watch } from 'vue';
import { cacheJobRunning, store } from '../lib/native.js';

const props = defineProps({
  // The page shown.
  mode: { type: String, required: true },
  // The pages that exist for this backend and this key.
  available: { type: Array, required: true },
});
const emit = defineEmits(['select']);

const LAST = 'oxinfer-nav-last';
const last = reactive(readLast());

function readLast() {
  try {
    const v = JSON.parse(sessionStorage.getItem(LAST) || '{}');
    return v && typeof v === 'object' ? v : {};
  } catch {
    return {};
  }
}

// What needs a look, from what the page already polls: a download or a load under way (Models),
// a member of the cluster that does not answer (Cluster).
const MOVING = ['queued', 'waiting', 'downloading', 'loading'];
const marks = computed(() => {
  const out = {};
  if (store.running.videoJobs && props.mode !== 'video') out.video = { kind: 'busy', text: 'video jobs in progress' };
  if ((store.running.image || store.running.imageJobs) && props.mode !== 'image') out.image = { kind: 'busy', text: 'generating an image' };
  if (store.running.speech && props.mode !== 'speak') out.speak = { kind: 'busy', text: 'generating audio' };
  if (store.running.vad && props.mode !== 'vad') out.vad = { kind: 'busy', text: 'locating speech' };
  if (store.running.separation && props.mode !== 'separate') out.separate = { kind: 'busy', text: 'separating stems' };
  if (store.running.isolation && props.mode !== 'isolate') out.isolate = { kind: 'busy', text: 'isolating voice' };
  if (store.running.transcription && props.mode !== 'transcribe') out.transcribe = { kind: 'busy', text: 'processing a recording' };
  if (store.running.ocr && props.mode !== 'ocr') out.ocr = { kind: 'busy', text: 'recognizing text' };
  if (store.running.chat && props.mode !== 'chat') out.chat = { kind: 'busy', text: 'writing a reply' };
  if (store.running.mediaJobs && props.mode !== 'jobs') out.jobs = { kind: 'busy', text: 'media jobs in progress' };
  if (store.running.responseJobs && props.mode !== 'responses') out.responses = { kind: 'busy', text: 'writing background replies' };
  if (store.running.compare && props.mode !== 'compare') out.compare = { kind: 'busy', text: 'comparing replies' };
  const s = store.status;
  const c = store.cluster;
  if (
    s?.downloads?.some(cacheJobRunning) ||
    c?.downloads?.some(cacheJobRunning) ||
    s?.models?.some((m) => MOVING.includes(m.state)) ||
    c?.models?.some((m) => m.loading?.length)
  ) {
    out.models = { kind: 'busy', text: 'a download or a load is under way' };
  }
  const away = c?.members?.filter((m) => ['down', 'unreachable', 'incompatible'].includes(m.state)).length || 0;
  if (away) out.cluster = { kind: 'warn', text: away === 1 ? 'a member does not answer' : `${away} members do not answer` };
  return out;
});

const entries = computed(() => {
  const out = [];
  for (const e of NAV) {
    const items = (e.items || [e]).filter((i) => props.available.includes(i.mode)).map((i) => ({ ...i, mark: marks.value[i.mode] || null }));
    if (!items.length) continue;
    if (items.length === 1) {
      out.push({ key: items[0].mode, label: items[0].label, target: items[0].mode, items: null, active: props.mode === items[0].mode, mark: items[0].mark });
      continue;
    }
    const remembered = items.find((i) => i.mode === last[e.id]);
    out.push({
      key: e.id,
      label: e.label,
      target: (remembered || items[0]).mode,
      items,
      active: items.some((i) => i.mode === props.mode),
      // The page shown says it itself in the second row.
      mark: items.find((i) => i.mark && i.mode !== props.mode)?.mark || null,
    });
  }
  return out;
});
const grouped = computed(() => entries.value.some((e) => e.items));
const open = computed(() => entries.value.find((e) => e.active && e.items) || null);

watch(
  () => props.mode,
  (m) => {
    const g = NAV.find((e) => e.items?.some((i) => i.mode === m));
    if (!g || last[g.id] === m) return;
    last[g.id] = m;
    try {
      sessionStorage.setItem(LAST, JSON.stringify(last));
    } catch {
      /* private mode: remembered while the page is open */
    }
  },
  { immediate: true },
);

// On phones the Tools group can otherwise take four rows. Scroll just
// this list, without moving the page below it or stealing keyboard focus.
const pages = ref(null);
const overflow = ref(false);
const earlier = ref(false);
const later = ref(false);
function edges() {
  const rail = pages.value?.parentElement;
  if (!rail) return;
  earlier.value = rail.scrollLeft > 1;
  later.value = rail.scrollWidth - rail.clientWidth - rail.scrollLeft > 1;
}
function reveal() {
  const rail = pages.value?.parentElement;
  const active = pages.value?.querySelector('a[aria-current]');
  if (!rail || !active) return;
  const { left, right } = active.getBoundingClientRect();
  const box = rail.getBoundingClientRect();
  if (left < box.left + 14 || right > box.right - 14) {
    rail.scrollLeft += (left + right - box.left - box.right) / 2;
  }
  edges();
}
function nudge(direction) {
  const rail = pages.value.parentElement;
  rail.scrollLeft += direction * rail.clientWidth * .75;
  edges();
}
watch(() => props.mode, reveal, { flush: 'post' });
watch(pages, (list, _, cleanup) => {
  if (!list) return;
  const group = list.closest('.sub');
  function size() {
    overflow.value = list.scrollWidth > group.clientWidth + 1;
    nextTick(reveal);
  }
  size();
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(size);
    observer.observe(list);
    observer.observe(group);
    cleanup(() => observer.disconnect());
  }
}, { flush: 'post' });

// The address of a page: this one's, with its `mode`.
function href(m) {
  const u = new URL(location.href);
  u.searchParams.set('mode', m);
  return u.pathname + u.search;
}

function go(e, m) {
  // A new tab or window when asked for one: the address is the page's own.
  if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  emit('select', m);
}
</script>

<template>
  <nav class="nav" aria-label="Pages">
    <slot name="brand" />
    <ul :class="['top', { many: entries.length > 4 }]">
      <li v-for="e in entries" :key="e.key">
        <a :href="href(e.target)" :aria-current="e.active ? (e.items ? 'true' : 'page') : undefined" :data-group="e.items ? e.key : undefined" @click="go($event, e.target)">
          {{ e.label }}<span v-if="e.mark" :class="['mark', e.mark.kind]" :title="e.mark.text"><span class="sr-only"> ({{ e.mark.text }})</span></span>
        </a>
      </li>
    </ul>
    <div v-if="grouped && open" class="sub">
      <button v-if="overflow" type="button" class="arrow" :disabled="!earlier" :aria-label="'Earlier ' + open.label + ' pages'" @click="nudge(-1)">
        <svg aria-hidden="true" width="18" height="18" viewBox="0 0 16 16"><path d="M10 3L5 8L10 13" /></svg>
      </button>
      <div class="rail" :class="{ earlier, later }" @scroll.passive="edges">
        <ul ref="pages" :aria-label="open.label">
          <li v-for="i in open.items" :key="i.mode">
            <a :href="href(i.mode)" :aria-current="i.mode === mode ? 'page' : undefined" @click="go($event, i.mode)">
              {{ i.label }}<span v-if="i.mark" :class="['mark', i.mark.kind]" :title="i.mark.text"><span class="sr-only"> ({{ i.mark.text }})</span></span>
            </a>
          </li>
        </ul>
      </div>
      <button v-if="overflow" type="button" class="arrow" :disabled="!later" :aria-label="'More ' + open.label + ' pages'" @click="nudge(1)">
        <svg aria-hidden="true" width="18" height="18" viewBox="0 0 16 16"><path d="M6 3L11 8L6 13" /></svg>
      </button>
    </div>
    <div class="aside"><slot /></div>
  </nav>
</template>

<style scoped>
.nav {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
  align-items: center;
  gap: 0 1rem;
}
ul {
  display: flex;
  flex-wrap: wrap;
  margin: 0;
  padding: 0;
  list-style: none;
}
a {
  display: block;
  font-family: var(--display);
  font-weight: 590;
  text-decoration: none;
  white-space: nowrap;
}
.top {
  padding: .2rem;
  border-radius: .7rem;
  gap: .15rem;
  background: var(--paper);
  border: 1px solid var(--line);
}
.top a {
  padding: .35rem clamp(.6rem, 1.25vw, 1.25rem);
  border-radius: .5rem;
  color: var(--ink);
  text-align: center;
}
.top a:hover, .sub a:hover { background: var(--surface); color: var(--verdigris-deep); }
.top a[aria-current] { background: var(--verdigris-deep); color: var(--paper); }
.aside {
  grid-row: 1;
  grid-column: 3;
  display: flex;
  align-items: center;
  justify-content: end;
  gap: .6rem;
}
.sub {
  display: grid;
  grid-column: 1 / -1;
  grid-template-columns: auto minmax(0, 1fr) auto;
  min-width: 0;
  border-top: 1px solid var(--line);
  margin: .7rem 0 -.7rem;
}
.rail {
  grid-column: 2;
  overflow-x: auto;
  overscroll-behavior-inline: contain;
  scrollbar-width: none;
  mask-image: linear-gradient(to right, var(--start, black), black .85rem, black calc(100% - .85rem), var(--end, black));
}
.rail.earlier { --start: transparent; }
.rail.later { --end: transparent; }
.rail::-webkit-scrollbar { display: none; }
.sub ul { gap: 0 1.15rem; justify-content: center; flex-wrap: nowrap; width: max-content; min-width: 100%; }
.sub a:focus-visible { outline-offset: -2px; }
.arrow { display: grid; place-items: center; min-width: 2.2rem; color: var(--verdigris-deep); border: 0; background: none; }
.arrow:disabled { opacity: .3; }
.arrow:not(:disabled):hover { background: var(--paper); }
.arrow svg { fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linejoin: round; stroke-linecap: round; }
.sub a {
  padding: .48rem .05rem;
  border-bottom: 2px solid transparent;
  color: var(--muted);
  font-size: .91rem;
}
.sub a[aria-current] { border-bottom-color: var(--verdigris); color: var(--verdigris-deep); }
.mark {
  display: inline-block;
  width: .43rem;
  height: .43rem;
  margin-left: .4rem;
  border-radius: 50%;
  vertical-align: .12em;
  background: var(--verdigris);
}
.mark.warn { background: var(--copper); }
.top a[aria-current] .mark.busy { background: currentColor; }
@media (max-width: 1120px) {
  .nav { grid-template-columns: minmax(0, 1fr) auto; }
  .top { grid-row: 2; grid-column: 1 / -1; margin-top: .6rem; }
  .top li { flex: 1 1 auto; }
  .aside { grid-column: 2; }
  .sub ul { gap: 0 1rem; }
}
@media (max-width: 620px) {
  .top.many { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: thin; }
  .top.many a { font-size: clamp(.82rem, 3.7vw, 1rem); padding: .55rem .15rem; }
  .top.many .mark { margin-left: .16rem; }
  .top a { padding: .4rem .15rem; font-size: .95rem; }
  .aside { gap: .3rem; }
  .sub ul { gap: 0 .85rem; }
}
</style>
