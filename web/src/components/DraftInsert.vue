<script setup>
// Only the active destination can receive text. An existing draft stays
// untouched until the user decides whether to replace it or add to it.
import { inject, onActivated, onDeactivated, onMounted, shallowRef } from 'vue';

const props = defineProps({ target: String, draft: String, example: String, occupied: Boolean });
const emit = defineEmits(['insert']);
const opening = inject('openingText', null);
const pending = shallowRef(null);

function receive() {
  if (opening?.value?.target !== props.target) return;
  pending.value = opening.value;
  opening.value = null;
  if (!props.occupied && (!props.draft || props.draft === props.example)) insert(false);
}
function insert(append) {
  const { text, files, model } = pending.value;
  emit('insert', append && props.draft ? props.draft + '\n\n' + text : text, { append, files, model });
  pending.value = null;
}
onMounted(receive);
onActivated(receive);
onDeactivated(() => { pending.value = null; });
</script>

<template>
  <section v-if="pending" class="insert" aria-label="Incoming text">
    <strong>You have a draft here</strong>
    <p class="hint" dir="auto">{{ pending.text.length > 160 ? pending.text.slice(0, 160) + '…' : pending.text }}</p>
    <p v-if="pending.files?.length" class="hint">Includes {{ pending.files.map(f => f.name).join(', ') }}</p>
    <div class="row-actions wrap">
      <button type="button" class="quiet" @click="insert(true)">{{ pending.files?.length ? 'Append text and files' : 'Append text' }}</button>
      <button type="button" class="quiet" @click="insert(false)">Replace draft</button>
      <button type="button" class="link" @click="pending = null">Keep draft</button>
    </div>
  </section>
</template>

<style scoped>
.insert { padding: 0.75rem; border: 1px solid var(--line); border-radius: 0.5rem; overflow-wrap: anywhere; }
.insert p { margin: 0.25rem 0 0.5rem; }
</style>
