<script setup>
// Resolve a destination only when the user opens the picker. A reference
// stays on the server and inline media stays in this tab until submission.
import { computed, inject, nextTick, onBeforeUnmount, onDeactivated, ref, watch } from 'vue';
import { store, allModels } from '../lib/native.js';
import { expired, linkExpired } from '../lib/files.js';
import { fileTools } from '../lib/fileTools.js';
import { decodeBase64 } from '../lib/binary.js';

const props = defineProps({
  file: Object, png: String, name: String, from: String, disabled: Boolean,
});
const openFile = inject('openFile');
const dialog = ref(null);
const choosing = ref(false);
const destination = ref('');
const pending = ref(false);
const error = ref('');
let controller;
const type = computed(() => props.file?.type || (props.png?.startsWith('data:image/png;base64,') ? 'image/png' : ''));
const tools = computed(() => choosing.value ?
  fileTools(allModels(), type.value, store.info?.features).filter(t => t.kind !== props.from) : []);
const route = computed(() => tools.value.find(t => t.key === destination.value));
const blocked = computed(() => pending.value || props.disabled || !route.value || !!store.running[route.value.kind]);

function close() {
  controller?.abort();
  pending.value = choosing.value = false;
  destination.value = error.value = '';
  dialog.value?.close();
}
onBeforeUnmount(close);
onDeactivated(close);
watch([() => props.file?.file_id, () => props.png, () => props.name], close);

async function choose() {
  choosing.value = true;
  await nextTick();
  if (choosing.value) dialog.value?.showModal();
}

async function open() {
  if (blocked.value) return;
  const key = destination.value;
  pending.value = true;
  error.value = '';
  controller = new AbortController();
  const { signal } = controller;
  try {
    let file = props.file;
    if (file?.file_id) {
      const files = store.api.files;
      file = files.items.find(f => f.file_id === file.file_id);
      if (!file || expired(file)) throw new Error('This file has expired or was removed.');
      if (linkExpired(file)) file = await files.lookup(file.file_id, signal);
    } else {
      const bytes = file instanceof Blob ? file : decodeBase64(props.png.slice('data:image/png;base64,'.length));
      file = new File([bytes], props.name, { type: type.value });
    }
    if (signal.aborted) return;
    const target = route.value;
    if (props.disabled || target?.key !== key || store.running[target.kind] || expired(file)) {
      throw new Error('This input or destination is no longer available.');
    }
    close();
    openFile({ route: target, file });
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) pending.value = false;
  }
}
</script>

<template>
  <template v-if="type">
    <button class="link" type="button" :disabled="disabled" aria-haspopup="dialog" @click="choose">Open with…</button>
    <dialog ref="dialog" aria-label="Open with" @close="close">
      <form v-if="choosing" class="stack chooser" @submit.prevent="open">
        <h2>Open with</h2>
        <p class="hint" dir="auto">{{ name || file?.name }}</p>
        <template v-if="tools.length">
          <label class="block">Tool and model
            <select class="field" v-model="destination" :disabled="pending" autofocus>
              <option value="">Choose a destination…</option>
              <option v-for="tool in tools" :key="tool.key" :value="tool.key" :disabled="!!store.running[tool.kind]">
                {{ tool.label }} · {{ tool.model.id }}{{ tool.model.remote ? ' (cluster)' : '' }}{{ store.running[tool.kind] ? ' · busy' : '' }}
              </option>
            </select>
          </label>
          <p class="hint">Review the input and settings before you run the model.</p>
        </template>
        <p v-else class="hint">No other available model accepts this file type.</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
        <div class="row-actions wrap">
          <button v-if="tools.length" type="submit" class="primary" :disabled="blocked">{{ pending ? 'Opening…' : 'Open' }}</button>
          <button class="quiet" type="button" @click="close">Cancel</button>
        </div>
      </form>
    </dialog>
  </template>
</template>

<style scoped>
dialog {
  width: min(30rem, 94vw);
  max-height: 85dvh;
  padding: 1.2rem;
  border: 1px solid var(--line);
  border-radius: .9rem;
  color: var(--ink);
  background: var(--surface);
  text-align: start;
  overflow-wrap: anywhere;
}
dialog::backdrop { background: rgb(0 0 0 / .42); }
.chooser { grid-template-columns: minmax(0, 1fr); }
.chooser :is(h2, p) { margin: 0; }
</style>
