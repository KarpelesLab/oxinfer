<script setup>
// Title is a task on a copy of the final assistant message. It never
// appends a turn, runs a tool or replaces the user's next draft.
import { onBeforeUnmount, onDeactivated, ref, watch } from 'vue';
import CopyText from './CopyText.vue';
const props = defineProps({ session: Object, settings: Object, reply: Object });
const title = ref('');
const busy = ref(false);
const error = ref('');
let controller;
function stop() {
  controller?.abort();
  busy.value = false;
}
watch(() => props.reply, () => {
  stop();
  title.value = error.value = '';
});
onBeforeUnmount(stop);
onDeactivated(stop);
async function suggest() {
  if (busy.value) return;
  controller = new AbortController();
  const { signal } = controller;
  busy.value = true;
  error.value = '';
  try {
    const text = await props.session.suggestTitle(props.settings, signal);
    if (!signal.aborted) title.value = text;
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) busy.value = false;
  }
}
</script>

<template>
  <div class="row-actions wrap">
    <template v-if="title">
      <strong dir="auto">{{ title }}</strong>
      <CopyText :text="title" label="Copy suggested title" />
    </template>
    <button v-else-if="busy" class="link" type="button" @click="stop">Cancel title</button>
    <button v-else class="link" type="button" title="Send the conversation to this model once for a short title" @click="suggest">Suggest title</button>
    <span v-if="error" class="error" role="alert">{{ error }}</span>
  </div>
</template>

<style scoped>
.row-actions { margin-top: .45rem; font-size: .9rem; overflow-wrap: anywhere; }
</style>
