<script setup>
import SegmentBoxes from './SegmentBoxes.vue';
import MediaJobOption from './MediaJobOption.vue';
import SettingsPanel from './SettingsPanel.vue';
import FileSource from './FileSource.vue';
import { appendMedia, mediaUrl, releaseUrl } from '../lib/files.js';
import { computed, inject, onBeforeUnmount, ref, watch } from 'vue';
import { store, modelsOf } from '../lib/native.js';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage']);
const model = computed({ get: () => store.chosen.segmentation || '', set: (v) => (store.chosen.segmentation = v) });
const prompt = ref('');
const threshold = ref(0.5);
const maskThreshold = ref(0.5);
const limit = ref(12);
const file = ref(null);
const preview = ref('');
const busy = ref(false);
const background = ref(null);
const error = ref('');
const result = ref(null);
const selected = ref([]);
const canvas = ref(null);
const mode = ref('Overlay');
const ready = computed(() => model.value && file.value && prompt.value.trim() && !busy.value && background.value?.ready !== false
  && [threshold.value, maskThreshold.value].every((v) => Number.isFinite(v) && v >= 0 && v <= 1)
  && Number.isInteger(limit.value) && limit.value > 0 && limit.value <= 100);
const openFile = inject('openFile');
const editors = computed(() => modelsOf('image').filter(m => m.capabilities?.includes('inpainting') &&
  !m.control_type && (!m.world_mode || (m.world_mode !== 'text' && result.value?.width === 2 * result.value?.height))));
const editor = ref('');
const preparing = ref(false);
let transfer;
watch(editors, (items) => {
  if (!items.some(m => m.id === editor.value)) editor.value = items[0]?.id || '';
}, { immediate: true });
function stopTransfer() {
  transfer?.abort();
  preparing.value = false;
}
watch([selected, editor], stopTransfer);
let controller;
let revision = 0;

function clear() {
  stopTransfer();
  background.value?.detach();
  controller?.abort();
  ++revision;
  error.value = '';
  result.value = null;
  selected.value = [];
}

watch([model, prompt, threshold, maskThreshold, limit], clear);
onBeforeUnmount(() => {
  clear();
  releaseUrl(preview.value);
});

function choose(selected) {
  clear();
  file.value = selected || null;
  releaseUrl(preview.value);
  preview.value = file.value ? mediaUrl(file.value) : '';
}

function showMasks(data) {
  const instances = data.instances.map((item, i) => ({
    ...item, source: item.mask?.file_id ? item.mask : undefined,
    mask: store.api.files.png(item.mask, `mask-${i + 1}.png`),
  }));
  result.value = { ...data, instances };
  selected.value = instances.map((_, i) => i);
}

async function run() {
  if (!ready.value) return;
  clear();
  busy.value = true;
  controller = new AbortController();
  const { signal } = controller;
  const body = new FormData();
  body.append('model', model.value);
  appendMedia(body, 'image', file.value);
  body.append('prompt', prompt.value.trim());
  body.append('threshold', threshold.value);
  body.append('mask_threshold', maskThreshold.value);
  body.append('max_masks', limit.value);
  if (store.api.files.reference()) body.append('file_mode', 'reference');
  try {
    if (background.value?.enabled) {
      await background.value.submit(body, signal, showMasks);
      return;
    }
    const r = await store.api.raw('v1/images/segment', { method: 'POST', body, signal });
    const data = await r.json();
    if (!signal.aborted) showMasks(data);
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    busy.value = false;
    controller = null;
  }
}

async function loadImage(src) {
  const image = new Image();
  image.src = src;
  await image.decode();
  return image;
}

// Recombine the selected one-bit masks in the browser. Changing the view
// or exporting a different object never reruns inference.
async function render(view, data, indices) {
  const { width, height, instances } = data;
  const output = document.createElement('canvas');
  output.width = width;
  output.height = height;
  const ctx = output.getContext('2d', { willReadFrequently: true });
  const original = preview.value;
  ctx.fillStyle = 'black';
  ctx.fillRect(0, 0, width, height);
  ctx.globalCompositeOperation = 'lighten';
  for (const i of indices) {
    if (data !== result.value) return;
    ctx.drawImage(await loadImage(instances[i].mask), 0, 0);
  }
  if (view === 'Mask') return output;
  ctx.globalCompositeOperation = 'source-over';
  const layer = ctx.getImageData(0, 0, width, height);
  const pixels = layer.data;
  for (let i = 0; i < pixels.length; i += 4) {
    pixels[i + 3] = pixels[i] ? (view === 'Cutout' ? 255 : 115) : 0;
    pixels[i] = 29;
    pixels[i + 1] = 190;
    pixels[i + 2] = 235;
  }
  ctx.putImageData(layer, 0, 0);
  ctx.globalCompositeOperation = view === 'Cutout' ? 'source-in' : 'destination-over';
  ctx.drawImage(await loadImage(original), 0, 0, width, height);
  return output;
}

watch([selected, mode, canvas], async () => {
  const id = ++revision;
  if (!canvas.value || !result.value) return;
  try {
    const image = await render(mode.value, result.value, selected.value);
    if (!image || id !== revision) return;
    canvas.value.width = image.width;
    canvas.value.height = image.height;
    canvas.value.getContext('2d').drawImage(image, 0, 0);
  } catch (e) {
    if (id === revision) error.value = e.message;
  }
}, { flush: 'post' });

async function inpaint(background) {
  const target = editor.value;
  if (!selected.value.length || !target || preparing.value || store.running.image) return;
  const files = store.api.files;
  error.value = '';
  preparing.value = true;
  transfer = new AbortController();
  const { signal } = transfer;
  try {
    const data = result.value;
    const indices = selected.value.slice();
    // Reuse a single stored mask without converting or uploading it. Only
    // a union, an inversion or an inline response needs a new PNG.
    const original = !background && indices.length === 1 && data.instances[indices[0]].source;
    let mask;
    if (original) {
      mask = await files.reuse(original, signal);
    } else {
      const image = await render('Mask', data, indices);
      if (!image || signal.aborted) return;
      if (background) {
        const ctx = image.getContext('2d');
        ctx.globalCompositeOperation = 'difference';
        ctx.fillStyle = 'white';
        ctx.fillRect(0, 0, image.width, image.height);
      }
      const blob = await new Promise(resolve => image.toBlob(resolve));
      if (!blob) throw new Error('Could not create the mask.');
      mask = new File([blob], 'selection.png', { type: 'image/png' });
    }
    if (signal.aborted) return;
    const input = await files.reuse(file.value, signal);
    if (signal.aborted) return;
    const model = editors.value.find(m => m.id === target);
    if (!model || store.running.image) throw new Error('This editor is no longer available.');
    openFile({ route: { kind: 'image', target: 'image', model }, file: input, mask });
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) preparing.value = false;
  }
}

async function save(view) {
  try {
    const image = await render(view, result.value, selected.value);
    if (!image) return;
    const blob = await new Promise((resolve) => image.toBlob(resolve));
    if (!blob) throw new Error('Could not create the PNG.');
    const link = document.createElement('a');
    link.download = view.toLowerCase() + '.png';
    link.href = URL.createObjectURL(blob);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  } catch (e) {
    error.value = e.message;
  }
}
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <ModelPicker v-model="model" kind="segmentation" title="Segmentation model" @manage="emit('manage')" />
      <section aria-labelledby="seg-settings">
        <h2 id="seg-settings">Settings</h2>
        <label class="inline">Confidence <input v-model="threshold" class="num" type="number" min="0" max="1" step="0.05" /></label>
        <p class="hint">Lower this to include less certain matches.</p>
        <label class="inline">Mask threshold <input v-model="maskThreshold" class="num" type="number" min="0" max="1" step="0.05" /></label>
        <p class="hint">Higher values keep fewer pixels around the edges.</p>
        <label class="inline">Maximum objects <input v-model="limit" class="num" type="number" min="1" max="100" /></label>
      </section>
    </SettingsPanel>
    <section class="pane" aria-label="Image segmentation">
      <div class="stack">
        <h2>Segment an image</h2>
        <label class="block">Image <input type="file" accept="image/png,image/jpeg,image/webp,image/gif,image/bmp" @change="choose($event.target.files[0])" /></label>
        <FileSource target="segmentation" accept="image" @pick="choose" />
        <p v-if="file?.file_id" class="hint">{{ file.name }}</p>
        <label class="block">Objects to find
          <input v-model="prompt" class="field" type="text" placeholder="e.g. red bicycle" @keydown.enter="run" />
        </label>
        <MediaJobOption v-if="store.api.files.enabled" ref="background" endpoint="v1/images/segment" :model="model" :disabled="busy" />
        <div class="actions">
          <button class="primary" type="button" :disabled="!ready" @click="run">{{ busy ? 'Finding objects…' : 'Find objects' }}</button>
          <button v-if="busy" type="button" @click="clear">Cancel</button>
          <span v-if="!model" class="hint">Choose an image segmentation model such as facebook/sam3.</span>
        </div>
        <p v-if="error" role="alert" class="error">{{ error }}</p>
        <template v-if="result?.instances.length">
          <div class="actions">
            <label class="inline">Preview
              <select v-model="mode"><option>Overlay</option><option>Mask</option><option>Cutout</option></select>
            </label>
            <button type="button" :disabled="!selected.length" @click="save('Mask')">Save mask</button>
            <button type="button" :disabled="!selected.length" @click="save('Cutout')">Save cutout</button>
            <SegmentBoxes :result="result" :selected="selected" />
          </div>
          <section v-if="editors.length" class="inpaint">
            <label class="block">Inpainting model
              <select v-model="editor" class="field">
                <option v-for="m in editors" :key="m.id" :value="m.id">{{ m.id }}{{ m.remote ? ' (cluster)' : '' }}</option>
              </select>
            </label>
            <p class="hint">Open the picture and mask in Image. Describe what to repaint there.</p>
            <div class="actions">
              <button type="button" class="quiet" :disabled="!selected.length || preparing || !!store.running.image" @click="inpaint(false)">Edit selection</button>
              <button type="button" class="quiet" :disabled="!selected.length || preparing || !!store.running.image" @click="inpaint(true)">Edit background</button>
              <span v-if="store.running.image" class="hint">An image is being generated.</span>
              <span v-else-if="preparing" role="status">Preparing mask…</span>
            </div>
          </section>
          <canvas ref="canvas" :aria-label="mode + ' of selected objects'" />
          <div class="actions">
            <strong role="status">{{ selected.length }} of {{ result.instances.length }} selected</strong>
            <button type="button" class="link" @click="selected = result.instances.map((_, i) => i)">Select all</button>
            <button type="button" class="link" @click="selected = []">Clear selection</button>
          </div>
          <label v-for="(obj, i) in result.instances" :key="i" class="match">
            <input v-model="selected" type="checkbox" :value="i" />
            <img :src="obj.mask" alt="" />
            <span>Object {{ i + 1 }} · {{ (obj.score * 100).toFixed(1) }}% confidence · {{ obj.area.toLocaleString() }} pixels</span>
          </label>
        </template>
        <template v-else>
          <p v-if="result" class="hint" role="status">No objects found. Try a shorter phrase or lower confidence.</p>
          <img v-if="preview" class="preview" :src="preview" alt="Selected input" />
        </template>
      </div>
    </section>
  </main>
</template>

<style scoped>
.inpaint { max-width: 34rem; min-width: 0; }
.actions, .match { display: flex; align-items: center; gap: 0.85rem; }
.actions { flex-wrap: wrap; }
.match { cursor: pointer; padding-block: 0.5rem; border-top: 1px solid var(--line); }
.match img { width: 4.5rem; height: 3.5rem; object-fit: contain; background: black; }
canvas, .preview { display: block; max-height: 50vh; max-width: 100%; object-fit: contain; }
canvas { background: repeating-conic-gradient(#9994 0 25%, #aaa1 0 50%) 0 / 18px 18px; }
</style>
