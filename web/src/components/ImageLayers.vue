<script setup>
// The model supplies layers in back-to-front order. Keep original indices
// stable through reordering so file IDs, refreshed URLs and downloads agree.
import { computed, nextTick, onBeforeUnmount, ref } from 'vue';
import { saveBlob } from '../lib/native.js';
import { initialLayout, resultFile } from '../lib/imageHistory.js';
import OpenWith from './OpenWith.vue';

const props = defineProps({
  entry: { type: Object, required: true },
  renew: { type: Function, required: true },
  checkDownload: { type: Function, required: true },
  editable: Boolean,
  disabled: Boolean,
});
const emit = defineEmits(['use', 'unavailable']);
const layout = defineModel('layout', { required: true });
const visible = computed(() => layout.value.filter(layer => layer.show && layer.opacity));
const busy = ref(false);
const error = ref('');
const blocked = computed(() => busy.value || props.disabled);
const images = new Map();
const number = id => props.entry.slots?.[id] ?? id;
let active = true;
onBeforeUnmount(() => { active = false; });

function move(position, delta) {
  const order = [...layout.value];
  order.splice(position + delta, 0, ...order.splice(position, 1));
  layout.value = order;
}
function reset() {
  layout.value = initialLayout(props.entry.layers);
}

async function combine(save) {
  if (!visible.value.length || blocked.value) return;
  busy.value = true;
  error.value = '';
  try {
    const entry = props.entry;
    if (!await props.renew(entry) || !active) return;
    await nextTick();
    const layers = visible.value.map(({ id, opacity }) => ({ image: images.get(id), opacity }));
    await Promise.all(layers.map(layer => layer.image.decode()));
    if (!active || props.disabled) return;
    const canvas = document.createElement('canvas');
    canvas.width = entry.width;
    canvas.height = entry.height;
    const ctx = canvas.getContext('2d');
    for (const { image, opacity } of layers) {
      if (image.naturalWidth !== entry.width || image.naturalHeight !== entry.height) throw new Error('Layer sizes differ.');
      ctx.globalAlpha = opacity / 100;
      ctx.drawImage(image, 0, 0);
    }
    if (save) {
      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
      if (!blob) throw new Error('Cannot encode layers.');
      if (active) saveBlob(blob, `oxinfer-${entry.seed ?? 'image'}-combined.png`);
    } else {
      emit('use', canvas.toDataURL('image/png'));
    }
  } catch {
    error.value = 'Could not combine the layers. Check that the visible PNGs are available and their dimensions match.';
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <section aria-label="Image layers">
    <h2>{{ layout.length }} {{ layout.length === 1 ? 'layer' : 'layers' }} · back to front</h2>
    <div class="layers checker" :style="{ aspectRatio: entry.width + ' / ' + entry.height }">
      <img v-for="layer in layout" v-show="layer.show" :key="layer.id"
        :ref="el => el ? images.set(layer.id, el) : images.delete(layer.id)"
        :src="entry.layers[layer.id]" @error="emit('unavailable')" :alt="'Layer ' + number(layer.id)" :style="{ opacity: layer.opacity / 100 }" />
    </div>
    <p v-if="entry.caption" class="hint">Generated caption · {{ entry.caption }}</p>
    <p class="hint">Adjust the layers and save the visible ones together as a transparent PNG. Each original stays available below.</p>
    <div class="row-actions wrap">
      <button type="button" class="quiet" :disabled="!visible.length || blocked" @click="combine(true)">Save visible layers as PNG</button>
      <button v-if="editable" type="button" class="link" :disabled="!visible.length || blocked" @click="combine(false)">Use visible layers as input</button>
      <button type="button" class="link" :disabled="blocked" @click="reset">Reset layers</button>
    </div>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <ol class="plain">
      <li v-for="(layer, i) in layout" :key="layer.id">
        <label class="inline">
          <input v-model="layer.show" type="checkbox" :disabled="blocked" />
          <img class="thumb checker" :src="entry.layers[layer.id]" alt="" /> Layer {{ number(layer.id) }}
        </label>
        <label class="slider">Opacity
          <input v-model.number="layer.opacity" :aria-label="'Layer ' + number(layer.id) + ' opacity'" type="range" min="0" max="100" :disabled="blocked || !layer.show" />
          <span>{{ layer.opacity }}%</span>
        </label>
        <div class="row-actions">
          <button type="button" class="link" :disabled="blocked || !i" :aria-label="'Move layer ' + number(layer.id) + ' back'" @click="move(i, -1)">Back</button>
          <button type="button" class="link" :disabled="blocked || i === layout.length - 1" :aria-label="'Move layer ' + number(layer.id) + ' forward'" @click="move(i, 1)">Forward</button>
        </div>
        <div class="row-actions wrap">
          <a class="link" :href="entry.layers[layer.id]" @click="checkDownload($event, entry.layers[layer.id])"
            :download="`oxinfer-${entry.seed ?? 'image'}-layer-${number(layer.id)}.png`">Save layer {{ number(layer.id) }} as PNG</a>
          <OpenWith :file="resultFile(entry, entry.layers[layer.id])" :png="entry.layers[layer.id]" :name="'layer-' + number(layer.id) + '.png'" from="image" :disabled="blocked" />
          <button v-if="editable" type="button" class="link" :disabled="blocked" @click="emit('use', entry.layers[layer.id])">Use as input</button>
        </div>
      </li>
    </ol>
  </section>
</template>

<style scoped>
.checker { background: repeating-conic-gradient(#9995 0 25%, #aaa1 0 50%) 0 / 16px 16px; }
.layers { position: relative; max-width: 768px; max-height: 45vh; }
.layers img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
li { display: flex; flex-wrap: wrap; align-items: center; gap: .6rem 1.2rem; padding: .75rem 0; border-bottom: 1px solid var(--line); }
.thumb { width: 4rem; height: 3rem; object-fit: contain; }
.slider { display: flex; flex: 1 1 14rem; align-items: center; gap: .4rem; }
.slider input { flex: 1; min-width: 4rem; accent-color: var(--verdigris); }
.slider span { font-variant-numeric: tabular-nums; width: 2.6rem; }
</style>
