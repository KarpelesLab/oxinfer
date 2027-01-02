<script setup>
// Only the active destination can receive text. An existing draft stays
// untouched until the user decides whether to replace it or add to it.
import { inject, onActivated, onDeactivated, onMounted, ref } from 'vue';

const props = defineProps({ target: String, draft: String, example: String });
const emit = defineEmits(['insert']);
const opening = inject('openingText', null);
const pending = ref('');

function receive() {
  if (opening?.value?.target !== props.target) return;
  pending.value = opening.value.text;
  opening.value = null;
  if (!props.draft || props.draft === props.example) insert(false);
}
function insert(append) {
  emit('insert', append && props.draft ? props.draft + '\n\n' + pending.value : pending.value);
  pending.value = '';
}
onMounted(receive);
onActivated(receive);
onDeactivated(() => { pending.value = ''; });
</script>

<template>
  <section v-if="pending" class="insert" aria-label="Incoming text">
    <strong>You have a draft here</strong>
    <p class="hint" dir="auto">{{ pending.length > 160 ? pending.slice(0, 160) + '…' : pending }}</p>
    <div class="row-actions wrap">
      <button type="button" class="quiet" @click="insert(true)">Append text</button>
      <button type="button" class="quiet" @click="insert(false)">Replace draft</button>
      <button type="button" class="link" @click="pending = ''">Keep draft</button>
    </div>
  </section>
</template>

<style scoped>
.insert { padding: 0.75rem; border: 1px solid var(--line); border-radius: 0.5rem; overflow-wrap: anywhere; }
.insert p { margin: 0.25rem 0 0.5rem; }
</style>
