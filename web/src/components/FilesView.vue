<script setup>
import { writeClipboard } from '../lib/clipboard.js';
import { computed, onBeforeUnmount, ref } from 'vue';
import { store, fmtBytes, allModels } from '../lib/native.js';
import { expired, linkExpired } from '../lib/files.js';
import { fileTools } from '../lib/fileTools.js';

const emit = defineEmits(['open']);
const files = store.api.files;
const pending = ref([]);
const id = ref('');
const busy = ref('');
const error = ref('');
const copied = ref('');
const deleting = ref('');
const choosing = ref('');
const destination = ref('');
const dragging = ref(false);
const chosen = computed(() => files.items.find(f => f.file_id === choosing.value));
const tools = computed(() => chosen.value ? fileTools(allModels(), chosen.value.type, store.info?.features) : []);
const route = computed(() => tools.value.find(t => t.key === destination.value));
const now = ref(Date.now());
const timer = setInterval(() => { now.value = Date.now(); }, 5000);
const rows = computed(() => files.items.map((file) => ({
  ...file, expired: file.expires_at && Number(file.expires_at) * 1000 <= now.value,
})));
let controller;

async function perform(action) {
  if (busy.value) return;
  error.value = copied.value = deleting.value = '';
  controller = new AbortController();
  try {
    await action(controller.signal);
  } catch (e) {
    if (e.name !== 'AbortError') error.value = e.message;
  } finally {
    controller = null;
    busy.value = '';
  }
}

function upload() {
  return perform(async (signal) => {
    while (pending.value.length) {
      const f = pending.value[0];
      busy.value = `Uploading ${f.name} (${fmtBytes(f.size)})…`;
      await files.upload(f, signal);
      pending.value.shift();
    }
  });
}

function drop(event) {
  dragging.value = false;
  if (!busy.value && event.dataTransfer.files.length) pending.value.push(...event.dataTransfer.files);
}

function open() {
  const file = chosen.value;
  const key = destination.value;
  if (!route.value || !file || expired(file)) return;
  return perform(async (signal) => {
    busy.value = 'Opening file…';
    const item = linkExpired(file) ? await files.lookup(file.file_id, signal) : file;
    if (signal.aborted) return;
    if (expired(item) || route.value?.key !== key) throw new Error('This file or model is no longer available.');
    emit('open', { file: item, route: route.value });
  });
}

function lookup(value) {
  return perform(async (signal) => {
    busy.value = 'Checking file…';
    await files.lookup(value, signal);
    id.value = '';
  });
}

async function copy(file) {
  error.value = '';
  try {
    await writeClipboard(file.file_id);
    copied.value = file.file_id;
  } catch {
    error.value = 'Clipboard access is unavailable. Select the ID in the list to copy it.';
  }
}

function remove(file) {
  return perform(async () => {
    busy.value = 'Deleting file…';
    if (expired(file)) files.items = files.items.filter((f) => f.file_id !== file.file_id);
    else await files.remove(file.file_id);
  });
}

onBeforeUnmount(() => { clearInterval(timer); controller?.abort(); });
</script>

<template>
  <main class="layout" @dragover.prevent="dragging = !busy && $event.dataTransfer.types.includes('Files')" @dragleave.self="dragging = false" @drop.prevent="drop">
    <aside class="side">
      <section>
        <h2>File handling</h2>
        <label class="block">Media in this tab
          <select v-model="files.mode" class="field">
            <option value="auto">Automatic</option>
            <option value="reference">Temporary files</option>
            <option value="inline">Inline</option>
          </select>
        </label>
        <p class="hint" v-if="files.mode === 'auto'">Uploads of 1 MiB or more and video downloads use temporary files. Smaller inputs travel with the request.</p>
        <p class="hint" v-else-if="files.mode === 'reference'">Upload media once and keep supported model outputs here for reuse.</p>
        <p class="hint" v-else>New inputs travel with the request. You can still choose a file by ID.</p>
        <p v-if="files.maxBytes" class="hint">Upload limit per file · {{ fmtBytes(files.maxBytes) }}</p>
      </section>
      <section>
        <h2>Upload</h2>
        <div class="drop" :class="{ dragging }" @dragleave="dragging = false">
          <p class="hint">Drop files here or choose them below.</p>
          <input type="file" multiple aria-label="Choose files to upload" :disabled="!!busy" @change="pending.push(...$event.target.files); $event.target.value = ''" />
        </div>
        <ul v-if="pending.length"><li v-for="(f, i) in pending" :key="i">{{ f.name }} · {{ fmtBytes(f.size) }}</li></ul>
        <button class="primary" :disabled="!pending.length || !!busy" @click="upload">Upload files</button>
        <button v-if="pending.length && !busy" class="link" @click="pending = []">Clear selection</button>
        <button v-if="busy && !busy.startsWith('Deleting')" class="quiet" @click="controller?.abort()">Cancel</button>
      </section>
      <form class="stack" @submit.prevent="lookup(id)">
        <label class="block">Find by file ID<input v-model.trim="id" class="field mono" placeholder="file-…" spellcheck="false" /></label>
        <button class="quiet" :disabled="!id || !!busy">Find file</button>
      </form>
      <p v-if="busy" class="hint" role="status">{{ busy }}</p>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
    </aside>
    <section class="pane" aria-label="Temporary files">
      <div class="stack">
        <h2>Temporary files</h2>
        <p class="hint">Choose these files in Chat and media tools, or copy an ID for another request. This list lasts until reload. Files remain on the server until they expire or you delete them.</p>
        <p class="hint">Anyone with a signed download link can use it until it expires. Share the file ID only with trusted clients.</p>
        <p v-if="!rows.length" class="empty">Upload a file or enter its ID to get started.</p>
        <article v-for="file in rows" :key="file.file_id">
          <h3>{{ file.name }}</h3>
          <p class="hint">{{ file.type }} · {{ fmtBytes(file.size) }}
            <template v-if="file.expired"> · Expired</template>
            <template v-else-if="file.expires_at"> · Expires {{ new Date(file.expires_at * 1000).toLocaleString() }}</template>
          </p>
          <code>{{ file.file_id }}</code>
          <div v-if="deleting === file.file_id" class="row-actions wrap">
            Delete this server file?
            <button class="quiet" @click="remove(file)">Confirm delete</button>
            <button class="link" @click="deleting = ''">Cancel</button>
          </div>
          <div v-else class="row-actions wrap">
            <template v-if="!file.expired">
              <button class="link" :disabled="!!busy" :aria-expanded="choosing === file.file_id" @click="choosing = choosing === file.file_id ? '' : file.file_id; destination = ''">Open with…</button>
              <button class="link" @click="copy(file)">{{ copied === file.file_id ? 'ID copied' : 'Copy ID' }}</button>
              <span v-if="linkExpired(file, now)" class="hint">Refresh the link to download.</span>
              <a v-else :href="file.download_url" :download="file.name" referrerpolicy="no-referrer">Download</a>
              <button class="link" :disabled="!!busy" @click="lookup(file.file_id)">Refresh link</button>
            </template>
            <button class="link" :disabled="!!busy" @click="file.expired ? remove(file) : deleting = file.file_id">{{ file.expired ? 'Dismiss' : 'Delete' }}</button>
          </div>
          <form v-if="choosing === file.file_id && !file.expired" class="stack chooser" @submit.prevent="open">
            <template v-if="tools.length">
              <label class="block">Tool and model
                <select class="field" v-model="destination" :disabled="!!busy">
                  <option value="">Choose a destination…</option>
                  <option v-for="tool in tools" :key="tool.key" :value="tool.key" :disabled="!!store.running[tool.kind]">
                    {{ tool.label }} · {{ tool.model.id }}{{ tool.model.remote ? ' (cluster)' : '' }}{{ store.running[tool.kind] ? ' · busy' : '' }}
                  </option>
                </select>
              </label>
              <p class="hint">Review the input and settings before you run the model.</p>
              <button class="primary" :disabled="!!busy || !route || !!store.running[route.kind]">Open</button>
            </template>
            <p v-else class="hint">No available model accepts this file type.</p>
          </form>
        </article>
      </div>
    </section>
  </main>
</template>

<style scoped>
.side, .stack, article { min-width: 0; overflow-wrap: anywhere; }
input { max-width: 100%; }
article { border-top: 1px solid var(--line); padding-top: 1rem; }
h3 { margin: 0; }
code { user-select: all; }
.row-actions { margin-top: 0.75rem; }
.chooser { max-width: 38rem; margin-top: .8rem; }
.chooser button { justify-self: start; }
.drop { border: 1px dashed var(--line); border-radius: .6rem; padding: .75rem; margin-bottom: .75rem; }
.drop .hint { margin-top: 0; }
.dragging { border-color: var(--verdigris-deep); background: var(--surface); }
</style>
