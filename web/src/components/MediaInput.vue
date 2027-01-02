<script setup>
import { computed, ref } from 'vue';
import FileSource from './FileSource.vue';
import { acceptFiles, textFile } from '../lib/files.js';

const props = defineProps({ target: String, label: String, accept: String, multiple: Boolean, testid: String });
const model = defineModel();
const source = ref(null);
const types = computed(() => props.accept.split(','));
const list = computed(() => props.multiple ? model.value || [] : model.value ? [model.value] : []);

function add(files) {
  if (files.length) model.value = props.multiple ? [...list.value, ...files] : files[0];
}

function choose(event) {
  if (event.target.files.length) source.value?.cancel();
  const files = [...event.target.files];
  add(types.value.includes('text') ? files.map(textFile) : files);
  event.target.value = '';
}

function remove(index) {
  model.value = props.multiple ? list.value.filter((_, i) => i !== index) : null;
}
</script>

<template>
  <div class="media-input">
    <label class="block">{{ label }}
      <input type="file" :multiple="multiple" :accept="acceptFiles(types)" :data-testid="testid" @change="choose" />
    </label>
    <FileSource ref="source" :target="target" :accept="accept" :label="'Reuse ' + label.toLowerCase()" @pick="add([$event])" />
    <p v-for="(file, index) in list" :key="index" class="hint">
      {{ file.name }}
      <button type="button" class="link" :aria-label="'Remove ' + file.name" @click="remove(index)">Remove</button>
    </p>
  </div>
</template>

<style scoped>
.media-input, .block { min-width: 0; }
input { max-width: 100%; }
p { overflow-wrap: anywhere; }
</style>
