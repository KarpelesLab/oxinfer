<script setup>
import { sizeFields } from '../lib/image.js';

const options = defineModel();
function clearHints() {
  for (const [key] of sizeFields) {
    delete options.value[key];
    delete options.value['negative_' + key];
  }
}
</script>

<template>
  <details class="more">
    <summary>SDXL framing</summary>
    <p class="hint">Only for Stable Diffusion XL. These hints guide composition. Choose the actual output dimensions under Size.</p>
    <label v-for="[key, label, order] in sizeFields" :key="key" class="block">{{ label }} ({{ order }})
      <input v-model.trim="options[key]" type="text" class="field" :placeholder="key === 'crops_coords_top_left' ? '0, 0' : 'Output size'" />
    </label>
    <details class="more">
      <summary>Negative prompt framing</summary>
      <p class="hint">Used with guidance above 1. Leave a field blank to use the value above.</p>
      <label v-for="[key, label, order] in sizeFields" :key="key" class="block">Negative {{ label.toLowerCase() }} ({{ order }})
        <input v-model.trim="options['negative_' + key]" type="text" class="field" placeholder="Same as above" />
      </label>
    </details>
    <button class="link" type="button" @click="clearHints">Reset framing</button>
  </details>
</template>
