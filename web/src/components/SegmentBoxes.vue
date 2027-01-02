<script setup>
import { saveBlob } from '../lib/native.js';
const props = defineProps({ result: { type: Object, required: true }, selected: Array });
function save() {
  const { width, height, model, instances } = props.result;
  // The mask and source can hold signed URLs, inline PNGs or Blob URLs.
  const rows = instances.filter((_, i) => !props.selected || props.selected.includes(i))
    .map(({ score, area, bbox }) => ({ score, area, bbox }));
  const text = JSON.stringify({ width, height, model, instances: rows });
  saveBlob(new Blob([text], { type: 'application/json' }), 'objects.json');
}
</script>

<template>
  <button class="link" type="button" @click="save" :disabled="selected?.length === 0">Save boxes as JSON</button>
</template>
