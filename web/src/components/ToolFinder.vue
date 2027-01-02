<script setup>
// Search stays in the tab. Only the pages granted to this key and models
// from its normal pickers are offered, including usable cluster entries.
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { allModels, modelTools, selectModelView, whereLine } from '../lib/native.js';
import { NAV } from './NavBar.vue';

const props = defineProps({ available: { type: Array, required: true } });
const emit = defineEmits(['select']);
const dialog = ref(null);
const input = ref(null);
const term = ref('');
const active = ref(0);
const open = ref(false);
const shortcut = /Mac|iPad|iPhone/.test(navigator.platform) ? '⌘ K' : 'Ctrl K';
const pages = NAV.flatMap((e) => (e.items || [e]).map(({ mode, label }) => ({
  page: mode, label, detail: e.items ? e.label : 'Page', key: mode,
})));

const entries = computed(() => {
  if (!open.value) return [];
  const items = [];
  for (const model of allModels()) {
    const location = model.cluster ? whereLine(model.cluster) : model.loaded ? 'Loaded' : 'Loads on first use';
    const rank = model.loaded || model.cluster?.loaded?.length ? 0 : model.cluster?.disk?.length ? 1 : 2;
    for (const t of modelTools(model)) {
      if (!props.available.includes(t.page)) continue;
      items.push({
        ...t, model, rank, key: t.kind + ':' + model.id, detail: location,
        search: [model.id, model.source, t.terms, model.video_pipeline, location].join(' ').toLowerCase(),
      });
    }
  }
  return items.sort((a, b) => a.rank - b.rank);
});

const results = computed(() => {
  if (!open.value) return [];
  const query = term.value.trim().toLowerCase();
  const words = query.split(/\s+/);
  const matches = text => words.every(w => text.includes(w));
  const models = entries.value.filter(item => matches(item.search));
  const links = pages.filter(p => props.available.includes(p.page) && matches([p.label, p.detail, p.page].join(' ').toLowerCase()));
  // Give an exact page name priority. With no search, start with resident models.
  const exact = p => query === p.page || query === p.label.toLowerCase();
  return [...links.filter(exact), ...models, ...links.filter(p => !exact(p))];
});
const selected = computed(() => results.value[active.value]);
watch(term, () => { active.value = 0; if (dialog.value) dialog.value.querySelector('.results').scrollTop = 0; });
watch([results, term], ([items, query], [before, prior]) => {
  // A load can finish while navigating. Keep the highlighted ID under the cursor.
  if (query !== prior || !before?.length) return;
  const i = items.findIndex(item => item.key === before[active.value]?.key);
  if (i >= 0 && items.length === before.length) active.value = i;
  else active.value = 0;
});
function show() {
  if (!dialog.value || document.querySelector('dialog[open]')) return;
  term.value = '';
  active.value = 0;
  open.value = true;
  dialog.value.showModal();
  input.value.focus();
  nextTick(() => { if (dialog.value) dialog.value.querySelector('.results').scrollTop = 0; });
}
function shortcutKey(e) {
  if (e.defaultPrevented || e.altKey || e.shiftKey || !(e.ctrlKey || e.metaKey) || e.key?.toLowerCase() !== 'k') return;
  e.preventDefault();
  if (dialog.value.open) dialog.value.close();
  else show();
}
function dismiss() {
  if (dialog.value?.open) dialog.value.close();
}
onMounted(() => {
  document.addEventListener('keydown', shortcutKey);
  window.addEventListener('popstate', dismiss);
});
onBeforeUnmount(() => {
  document.removeEventListener('keydown', shortcutKey);
  window.removeEventListener('popstate', dismiss);
});
function step(by) {
  const count = results.value.length;
  if (!count) return;
  active.value = (active.value + count + by) % count;
  nextTick(() => document.getElementById('finder-item-' + active.value)?.scrollIntoView({ block: 'nearest' }));
}
function choose(item) {
  if (!item || !props.available.includes(item.page)) return;
  const page = item.model ? selectModelView(item.model, item.kind) : item.page;
  if (!page) return;
  dialog.value.close();
  emit('select', page);
}
</script>

<template>
  <button class="find" type="button" aria-label="Find tools and models" aria-haspopup="dialog" aria-keyshortcuts="Control+k Meta+k" @click="show">
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></svg>
    Find <kbd>{{ shortcut }}</kbd>
  </button>
  <dialog ref="dialog" aria-label="Find tools and models" @close="open = false" @click.self="dialog.close()">
    <div class="sheet">
      <div class="search">
        <svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></svg>
        <input ref="input" v-model="term" type="search" spellcheck="false" autocomplete="off" autofocus
          role="combobox" aria-expanded="true" aria-controls="finder-items" aria-autocomplete="list"
          :aria-activedescendant="selected ? 'finder-item-' + active : undefined"
          aria-label="Search tools and models" placeholder="Search tasks, models or pages"
          @keydown.down.prevent="step(1)" @keydown.up.prevent="step(-1)" @keydown.enter.prevent="!$event.isComposing && choose(selected)" />
        <button type="button" aria-label="Close search" @click="dialog.close()">×</button>
      </div>
      <div id="finder-items" class="results" role="listbox" aria-label="Matches">
        <div v-for="(item, i) in results" :key="item.key" :id="'finder-item-' + i" role="option" :aria-selected="i === active"
          @click="choose(item)">
          <div class="name"><strong>{{ item.label }}</strong><span v-if="item.model">{{ item.model.id }}</span></div>
          <div class="description"><span v-if="item.hint">{{ item.hint }}</span><span>{{ item.detail }}</span></div>
        </div>
        <p v-if="!results.length" class="empty-note">No tools match. Try a model name or a task like “translate”.</p>
      </div>
      <footer><span aria-live="polite">{{ results.length }} {{ results.length === 1 ? 'result' : 'results' }}</span>
        <span class="keys">↑ ↓ Move &nbsp; ↵ Open &nbsp; Esc Close</span>
      </footer>
    </div>
  </dialog>
</template>

<style scoped>
.find, kbd { display: inline-flex; align-items: center; justify-content: center; gap: .45rem; }
.find { color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: .55rem; padding: .32rem .65rem; min-height: 2.2rem; font-weight: 550; }
.find:hover { border-color: var(--verdigris); }
kbd { font: inherit; font-size: .75rem; color: var(--muted); white-space: nowrap; border: 1px solid var(--line); padding: 0 .28rem; border-radius: .25rem; }
dialog { margin: min(12dvh, 6rem) auto auto; padding: 0; width: min(38rem, calc(100vw - 1.25rem)); max-width: none; color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: 1rem; box-shadow: 0 22px 72px #081d2444; }
dialog::backdrop { background: #081d2470; }
.sheet { display: flex; flex-direction: column; max-height: 76dvh; }
.search { padding: .6rem 1rem; border-bottom: 1px solid var(--line); display: flex; align-items: center; gap: .65rem; color: var(--verdigris-deep); }
input { flex: 1; min-width: 0; padding: .4rem 0; background: transparent; font-size: 1.08rem; color: var(--ink); outline: none; border: none; }
.search:focus-within { box-shadow: inset 0 -2px var(--verdigris); }
.search button { border: none; background: transparent; font-size: 1.45rem; padding: 0 .5rem; color: var(--muted); }
.results { padding: .45rem; overflow: auto; overscroll-behavior: contain; }
[role=option] { padding: .53rem .8rem; border-radius: .5rem; cursor: pointer; overflow-wrap: anywhere; }
[role=option]:hover { background: var(--paper); }
[role=option][aria-selected=true] { background: color-mix(in srgb, var(--verdigris) 13%, var(--surface)); box-shadow: inset 3px 0 var(--verdigris); }
.name, .description, footer { display: flex; align-items: baseline; justify-content: space-between; gap: .4rem; }
.name span { text-align: right; font-size: .92rem; }
strong { flex-shrink: 0; font-family: var(--display); }
.description, footer { color: var(--muted); font-size: .82rem; }
.description span:last-child { margin-left: auto; text-align: right; }
footer { padding: .6rem 1.25rem; border-top: 1px solid var(--line); }
.empty-note { padding: 0 .8rem; }
@media (max-width: 620px) {
  kbd, .keys { display: none; }
  dialog { margin-top: 2dvh; }
  .sheet { max-height: 70dvh; }
  .name, .description { display: block; }
  .name span, .description span { display: block; text-align: left !important; }
}
</style>
