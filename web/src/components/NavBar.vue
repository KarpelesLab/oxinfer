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
    ],
  },
  {
    id: 'tools',
    label: 'Tools',
    items: [
      { mode: 'files', label: 'Files' },
      { mode: 'embed', label: 'Embed' },
      { mode: 'rerank', label: 'Rerank' },
      { mode: 'segment', label: 'Segment' },
      { mode: 'depth', label: 'Depth' },
      { mode: 'ocr', label: 'OCR' },
      { mode: 'computer-use', label: 'Computer use' },
      { mode: 'text', label: 'Text tools' },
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
import { computed, reactive, watch } from 'vue';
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
    <ul :class="['top', { many: entries.length > 4 }]">
      <li v-for="e in entries" :key="e.key">
        <a :href="href(e.target)" :aria-current="e.active ? (e.items ? 'true' : 'page') : undefined" :data-group="e.items ? e.key : undefined" @click="go($event, e.target)">
          {{ e.label }}<span v-if="e.mark" :class="['mark', e.mark.kind]" :title="e.mark.text"><span class="sr-only"> ({{ e.mark.text }})</span></span>
        </a>
      </li>
    </ul>
    <div v-if="grouped" class="sub">
      <ul v-if="open" :aria-label="open.label">
        <li v-for="i in open.items" :key="i.mode">
          <a :href="href(i.mode)" :aria-current="i.mode === mode ? 'page' : undefined" @click="go($event, i.mode)">
            {{ i.label }}<span v-if="i.mark" :class="['mark', i.mark.kind]" :title="i.mark.text"><span class="sr-only"> ({{ i.mark.text }})</span></span>
          </a>
        </li>
      </ul>
    </div>
    <div class="aside"><slot /></div>
  </nav>
</template>

<style scoped>
.nav {
  display: grid;
  grid-template-columns: auto auto;
  justify-content: start;
  align-items: center;
  gap: 0 1.25rem;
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
  font-weight: 600;
  text-decoration: none;
  white-space: nowrap;
}

/* The top row: one bordered strip. Its cells stretch, so that a strip that wraps (a phone)
   keeps full rows; the lines between them are the strip's own colour showing through. */
.top {
  gap: 1px;
  border: 1px solid var(--line);
  border-radius: 4px;
  overflow: hidden;
  background: var(--line);
}
.top li {
  flex: 1 1 auto;
  display: flex;
}
.top a {
  flex: 1;
  padding: 0.35rem 0.9rem;
  background: var(--paper);
  color: var(--ink);
  text-align: center;
}
.top a[aria-current] {
  background: var(--verdigris-deep);
  color: var(--paper);
}
/* The strip clips what is outside it: the focus ring goes inside the cell. */
.top a:focus-visible {
  outline: 2px solid currentColor;
  outline-offset: -4px;
}

/* The second row: the pages of the group shown. Its height is kept when the page shown is in no
   group, so that the page below does not move from one page to the next. */
.sub {
  grid-row: 2;
  grid-column: 1 / -1;
  min-height: 2.4rem;
  padding-top: 0.4rem;
}
.aside {
  grid-row: 1;
  grid-column: 2;
}
.sub ul {
  gap: 0 1.4rem;
}
.sub a {
  padding: 0.15rem 0 0.2rem;
  border-bottom: 2px solid transparent;
  color: var(--muted);
  font-size: 0.95rem;
}
.sub a:hover {
  color: var(--ink);
}
.sub a[aria-current] {
  border-bottom-color: var(--verdigris);
  color: var(--ink);
}

.mark {
  display: inline-block;
  width: 0.45rem;
  height: 0.45rem;
  margin-left: 0.4rem;
  border-radius: 50%;
  vertical-align: 0.12em;
  background: var(--verdigris);
}
.mark.warn {
  background: var(--copper);
}
.top a[aria-current] .mark.busy {
  background: currentColor;
}

@media (max-width: 520px) {
  .nav {
    grid-template-columns: 1fr;
  }
  .aside {
    grid-row: 3;
    grid-column: 1;
    margin-top: 0.25rem;
  }
  .top a {
    padding: 0.4rem 0.6rem;
  }
  /* Five entries or more take two rows there: three to a row. */
  .top.many li {
    flex-basis: 30%;
  }
}
</style>
