<script setup>
// Keep streaming costs independent of the number of chunks. Only the newest
// piece is animated. The Markdown parser loads on the first answer and runs
// once it has finished, with plain text available throughout.
import { onMounted, ref, shallowRef, watch } from 'vue';

const props = defineProps({ text: { type: String, required: true }, streaming: Boolean, plain: Boolean });
const formatter = shallowRef(null);
onMounted(() => {
  import('./FormattedReply.js').then(m => { formatter.value = m.default; }).catch(() => {});
});
const prefix = ref('');
let shown = '';
let revision = 0;
watch(() => props.text, text => {
  if (props.streaming) {
    prefix.value = text.startsWith(shown) ? shown : '';
    revision++;
  }
  shown = text;
}, { immediate: true });
</script>

<template>
  <div class="reply">
    <div v-if="streaming" class="plain">{{ prefix }}<span class="piece" :key="revision">{{ text.slice(prefix.length) }}</span></div>
    <component v-else-if="!plain && formatter && text.length <= 131072" :is="formatter" :text="text" />
    <div v-else class="plain">{{ text }}</div>
  </div>
</template>

<style scoped>
.reply { margin: 0; overflow-wrap: anywhere; }
.reply :deep(.plain), .reply :deep(p) { white-space: pre-wrap; }
.reply :deep(:is(p, ul, ol, blockquote, .snippet, .table-wrap)) { margin: 0 0 .8em; }
.reply :deep(.formatted > :last-child), .reply :deep(li > :last-child) { margin-bottom: 0; }
.reply :deep(:is(ul, ol)) { padding-left: 1.5rem; }
.reply :deep(li + li) { margin-top: .3em; }
.reply :deep(:is(h4, h5, h6)) { font-family: var(--display); margin: 1em 0 .45em; font-size: 1.08rem; }
.reply :deep(h4) { font-size: 1.25rem; }
.reply :deep(.formatted > :first-child) { margin-top: 0; }
.reply :deep(blockquote) { padding-left: .8em; border-left: 3px solid var(--line); color: var(--muted); }
.reply :deep(code) { background: var(--surface); font-size: .9em; padding: .08em .25em; border-radius: .25rem; }
.reply :deep(.snippet), .reply :deep(.table-wrap) { border: 1px solid var(--line); border-radius: .65rem; overflow: auto; }
.reply :deep(.snippet) { background: var(--surface); }
.reply :deep(.code-header) { display: flex; align-items: center; justify-content: space-between; padding: .4rem .85rem; color: var(--muted); font-size: .85rem; border-bottom: 1px solid var(--line); }
.reply :deep(pre) { overflow: auto; padding: .8rem; margin: 0; line-height: 1.45; }
.reply :deep(pre code) { padding: 0; }
.reply :deep(table) { width: 100%; border-collapse: collapse; }
.reply :deep(th) { text-align: left; background: var(--surface); }
.reply :deep(:is(th, td)) { padding: .35rem .7rem; min-width: 5rem; vertical-align: top; }
.reply :deep(td) { border-top: 1px solid var(--line); }
.piece { animation: oxidize 1.4s ease-out both; }
@keyframes oxidize { from { color: var(--copper); } to { color: var(--ink); } }
@media (prefers-reduced-motion: reduce) { .piece { animation: none; } }
</style>
