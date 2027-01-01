<script setup>
// Keep the controls mounted when folded, so resizing, switching the model
// or returning from the file chooser doesn't throw away the form.
import { provide, ref, useId } from 'vue';
defineProps({
  label: { type: String, default: 'Model and settings' },
  summary: { type: String, default: '' },
  // A form that has no model yet stays within reach on the first visit.
  required: Boolean,
});
const panel = useId();
const expanded = ref(null);
provide('expandSettings', () => { expanded.value = true; });
</script>

<template>
  <aside class="side collapsible">
    <button class="disclosure" type="button" :aria-controls="panel" :aria-expanded="expanded ?? required" @click="expanded = !(expanded ?? required)">
      <span class="label">{{ label }}</span>
      <strong v-if="summary">{{ summary }}</strong>
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M3 6l5 5 5-5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" />
      </svg>
    </button>
    <div :id="panel" class="settings"><slot /></div>
  </aside>
</template>

<style scoped>
.disclosure { display: none; }
@media (max-width: 760px) {
  .side.collapsible { padding: 0; overflow: visible; }
  .disclosure {
    display: flex;
    gap: .6rem;
    align-items: center;
    background: var(--surface);
    color: var(--verdigris-deep);
    width: 100%;
    padding: .65rem 1rem;
    border: 0;
    font-weight: 600;
    text-align: left;
    min-height: 3rem;
  }
  .label { flex: none; }
  strong {
    color: var(--ink);
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-size: .9rem;
    margin-left: auto;
  }
  svg { flex: none; }
  .disclosure[aria-expanded=true] svg { transform: rotate(180deg); }
  .disclosure[aria-expanded=false] + .settings { display: none; }
  .settings { padding: 0 1rem 1.25rem; }
}
</style>
