<script setup>
import FileSource from './FileSource.vue';
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { store, saveBlob, fmtWeights } from '../lib/native.js';
import { cosine, embedAudio } from '../lib/embeddings.js';

const props = defineProps({ model: { type: String, required: true } });
const files = shallowRef([]);
const pooling = ref('mean');
const progress = shallowRef(null);
const error = ref('');
const clips = shallowRef([]);
const selected = ref(0);
const frame = ref(1);
const clip = computed(() => clips.value[selected.value]);
const row = computed(() => clip.value?.vector(frame.value - 1));
const reference = computed(() => clips.value[0]?.vector(0));
watch(selected, () => { frame.value = 1; });

function reset() {
  progress.value?.abort();
  progress.value = null;
  clips.value = [];
  selected.value = 0;
  frame.value = 1;
  error.value = '';
}

watch([files, pooling, () => props.model], reset);
onBeforeUnmount(reset);

async function run() {
  reset();
  progress.value = new AbortController();
  const { signal } = progress.value;
  try {
    const data = await embedAudio(store.api, props.model, files.value, pooling.value, signal);
    if (!signal.aborted) clips.value = data;
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) progress.value = null;
  }
}

function save() {
  const { name, bytes } = clip.value;
  saveBlob(new Blob([bytes], { type: 'application/octet-stream' }), name + '.f32');
}
</script>

<template>
  <section class="pane" aria-label="Audio embeddings">
    <div class="stack">
      <h2>Embed audio</h2>
      <p class="hint">Choose a GigaAM model. Its speech recognition and self-supervised models both produce audio embeddings.</p>
      <label class="block">Audio files
        <input type="file" multiple :accept="store.info?.features?.media ? 'audio/*' : 'audio/wav,.wav'" @change="files = Array.from($event.target.files)" />
      </label>
      <FileSource target="audio_embedding" accept="audio" label="Add temporary audio" @pick="files = [...files, $event]" />
      <p v-if="files.some(f => f.file_id)" class="hint">{{ files.map(f => f.name).join(', ') }} <button class="link" @click="files = []">Clear</button></p>
      <label class="block">Pooling
        <select v-model="pooling" class="field">
          <option value="mean">Mean (one vector per file)</option>
          <option value="none">None (one vector per frame)</option>
        </select>
      </label>
      <p v-if="pooling === 'mean'" class="hint">Select several files to compare each recording with the first.</p>
      <p v-else class="hint">Per-frame vectors can be large. Start with a short clip.</p>
      <div class="row">
        <button class="primary" type="button" :disabled="!files.length || !model || !!progress" @click="run">{{ progress ? 'Embedding…' : 'Embed audio' }}</button>
        <button v-if="progress" class="link" type="button" @click="reset">Cancel</button>
      </div>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <template v-if="clip">
        <label v-if="clips.length > 1" class="block">Recording
          <select class="field" v-model="selected">
            <option v-for="item in clips" :key="item.index" :value="item.index">{{ item.index + 1 }}. {{ item.name }}</option>
          </select>
        </label>
        <p class="status" role="status">{{ clip.frames }} frames · {{ (clip.frame_secs * 1000).toFixed(1) }} ms per frame · {{ clip.dim }} dimensions</p>
        <p v-if="pooling === 'mean' && clips.length > 1" class="hint">Cosine similarity to {{ clips[0].name }} · {{ cosine(reference, row).toFixed(4) }}</p>
        <label v-if="clip.rows > 1" class="block">Frame {{ frame }}
          <input v-model.number="frame" type="range" min="1" :max="clip.rows" />
        </label>
        <p class="mono">{{ row.slice(0, 8).map((v) => v.toFixed(5)).join(', ') }}{{ row.length > 8 ? '…' : '' }}</p>
        <button type="button" class="link" @click="save">Save {{ clip.rows }} × {{ clip.dim }} float32 values ({{ fmtWeights(clip.bytes.length) }})</button>
        <p class="hint">Little-endian values in frame order.</p>
      </template>
    </div>
  </section>
</template>

<style scoped>
.stack { grid-template-columns: minmax(0, 1fr); }
input, select { min-width: 0; max-width: 100%; }
.hint { overflow-wrap: anywhere; }
.link { justify-self: start; }
</style>
