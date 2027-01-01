<script setup>
import { computed, ref, watch, onBeforeUnmount } from 'vue';

const key = 'oxinfer-appearance';
const options = ['system', 'light', 'dark'];
const system = matchMedia('(prefers-color-scheme: dark)');
const choice = ref('system');
try {
  const saved = localStorage.getItem(key);
  if (options.includes(saved)) choice.value = saved;
} catch { /* Private windows can still switch for this page. */ }
const next = computed(() => options[(options.indexOf(choice.value) + 1) % options.length]);
function apply() {
  document.documentElement.dataset.appearance = choice.value === 'system' ? (system.matches ? 'dark' : 'light') : choice.value;
}
function cycle() {
  choice.value = next.value;
  try { localStorage.setItem(key, choice.value); } catch { /* In memory only. */ }
}
system.addEventListener('change', apply);
onBeforeUnmount(() => system.removeEventListener('change', apply));
watch(choice, apply, { immediate: true });
</script>

<template>
  <button type="button" :aria-label="`Appearance is ${choice}. Switch to ${next}`" :title="`Switch to ${next} appearance`" @click="cycle">
    <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <g v-if="choice === 'system'"><rect x="2" y="4" width="20" height="13" rx="2"/><path d="M8 21h8m-4-4v4"/></g>
      <path v-else-if="choice === 'dark'" d="M21 13a9 9 0 1 1-10-10 7 7 0 0 0 10 10Z"/>
      <g v-else><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5"/></g>
    </svg>
  </button>
</template>

<style scoped>
button { display: grid; place-items: center; width: 2.2rem; height: 2.2rem; border-radius: .5rem; border: 0; background: transparent; color: var(--muted); }
button:hover { background: var(--paper); color: var(--ink); }
</style>
