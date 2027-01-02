<script setup>
import MediaJobOption from './MediaJobOption.vue';
// The viewer is a downloadable HTML document. Never insert it into this page.
import { computed, onBeforeUnmount, ref, watch } from 'vue';
import { fmtBytes, store } from '../lib/native.js';
import { mediaUrl, releaseUrl } from '../lib/files.js';
import MediaInput from './MediaInput.vue';

const props = defineProps({ model: String });
const image = ref(null);
const depth = ref(null);
const foreground = ref([]);
const sky = ref(null);
const format = ref('glb');
const stride = ref(2);
const jump = ref(0.1);
const backdrop = ref(true);
const output = ref(null);
const busy = ref(false);
const background = ref(null);
const error = ref('');
const mesh = computed(() => format.value !== 'f32');
const formats = { glb: 'GLB mesh', ply: 'PLY mesh', viewer: 'Offline HTML viewer', f32: 'Radial depth (float32)' };
let controller;

function reset() {
  background.value?.detach();
  controller?.abort();
  controller = null;
  busy.value = false;
  error.value = '';
  releaseUrl(output.value?.url);
  output.value = null;
}
watch([() => props.model, image, depth, foreground, sky, format, stride, jump, backdrop], reset);
onBeforeUnmount(reset);

async function run() {
  if (busy.value || background.value?.ready === false || !image.value || !(props.model || depth.value)) return;
  reset();
  controller = new AbortController();
  const { signal } = controller;
  busy.value = true;
  const files = store.api.files;
  const name = 'world.' + (format.value === 'viewer' ? 'html' : format.value);
  try {
    if (mesh.value && foreground.value.length > 8) throw new Error('Choose at most eight foreground masks.');
    const body = { image: await files.dataUrl(image.value, signal), response_format: format.value };
    if (files.reference(true)) body.file_mode = 'reference';
    if (depth.value) body.depth_map = await files.dataUrl(depth.value, signal);
    else body.model = props.model;
    if (mesh.value) {
      body.mesh_stride = stride.value;
      body.max_depth_jump = jump.value;
      if (format.value !== 'ply') body.backdrop = backdrop.value;
      if (sky.value) body.sky_mask = await files.dataUrl(sky.value, signal);
      for (const mask of foreground.value) (body.foreground_masks ??= []).push(await files.dataUrl(mask, signal));
    }
    if (background.value?.enabled) {
      await background.value.submit(body, signal, v => {
        const file = files.remember(v, { name });
        output.value = { url: mediaUrl(file), size: file.size, name };
      });
      return;
    }
    const r = await store.api.raw('v1/images/world', { method: 'POST', json: body, signal });
    const file = await files.media(r, { name });
    if (!signal.aborted) output.value = { url: mediaUrl(file), size: file.size, name };
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) {
      busy.value = false;
      controller = null;
    }
  }
}
</script>

<template>
  <form class="stack" @submit.prevent="run">
    <MediaInput target="panorama" label="Panorama" accept="image" v-model="image" />
    <p class="hint">Choose a 2:1 panorama from 4 × 2 to 4096 × 2048 pixels.</p>
    <MediaInput label="Radial depth map (optional)" accept=".f32,.bin,application/octet-stream" v-model="depth" />
    <p class="hint">A saved map replaces model inference. It must contain one positive little-endian float32 distance per pixel, in row order.</p>
    <label class="block">Export format
      <select class="field" v-model="format">
        <option v-for="(label, key) in formats" :key="key" :value="key">{{ label }}</option>
      </select>
    </label>
    <details v-if="mesh" class="more">
      <summary>Layers and mesh</summary>
      <MediaInput label="Foreground masks" accept="image" multiple v-model="foreground" />
      <MediaInput label="Sky mask" accept="image" v-model="sky" />
      <p class="hint">White selects a layer. Add up to eight foreground masks, nearest first.</p>
      <label class="inline">Mesh stride (pixels) <input type="number" class="num" min="1" max="64" required v-model="stride" /></label>
      <p class="hint">A larger stride produces fewer triangles.</p>
      <label class="inline">Maximum relative depth jump <input type="number" class="num" step="any" min="0" required v-model="jump" /></label>
      <p class="hint">Use 0 to keep triangles across depth changes.</p>
      <label v-if="format !== 'ply'" class="inline"><input type="checkbox" v-model="backdrop" /> Show the panorama behind gaps</label>
    </details>
    <MediaJobOption v-if="store.api.files.enabled" ref="background" endpoint="v1/images/world" :model="model" :disabled="busy" />
    <p v-if="!depth && !model" class="hint">Choose a Depth Pro model or supply a radial depth map.</p>
    <div>
      <button v-if="busy" type="button" class="quiet" @click="reset">Cancel</button>
      <button v-else class="primary" :disabled="!image || (!depth && !model) || background?.ready === false">Build {{ formats[format] }}</button>
    </div>
    <p v-if="busy" class="working" role="status">{{ depth ? 'Exporting…' : 'Combining depth from twelve views…' }}</p>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <a v-if="output" :href="output.url" :download="output.name" referrerpolicy="no-referrer">Download {{ output.name }} ({{ fmtBytes(output.size) }})</a>
  </form>
</template>
