<script setup>
// Only send nonempty settings. Local model names and cluster aliases may
// conceal the pipeline family, so let the user choose the advanced controls.
import { ref, watch } from 'vue';
import SdxlSizeHints from './SdxlSizeHints.vue';
const props = defineProps({ upscale: Boolean, editing: Boolean, xl: Boolean, sd: Boolean });
const options = defineModel();
const family = ref(props.xl || props.sd ? 'Stable Diffusion' : '');
watch(() => props.sd, known => {
  if (known && family.value !== 'Stable Diffusion') {
    options.value = {};
    family.value = 'Stable Diffusion';
  }
});
watch(() => props.xl, (xl) => {
  // A previously unknown model can report its pipeline after first load.
  if (xl && !family.value) family.value = 'Stable Diffusion';
  if (!xl && family.value === 'Stable Diffusion') options.value = {};
});
const moss = [
  ['uncond_skip_layers', 'Unconditional skip layers', 'text'], ['slg_layers', 'SLG layers', 'text'],
  ['slg_scale', 'SLG scale'], ['slg_start', 'SLG start'], ['slg_stop', 'SLG stop'], ['shift', 'Shift'],
  ['schedule', 'Schedule', ['moss', 'simple', 'beta', 'beta57']], ['sampler', 'Sampler', ['euler', 'er_sde']],
  ['noise', 'Noise', ['oxinfer', 'torch']], ['trigger', 'Trigger word', 'text'],
];
const nemo = [
  ['temperature', 'Temperature'], ['top_p', 'Top-p'], ['top_k', 'Top-k'], ['max_tokens', 'Max tokens'],
  ['structure', 'Structure', ['grid', 'free']], ['system_prompt', 'System prompt', 'text'],
  ['image_guidance', 'Image guidance'], ['source_layout', 'Source layout', ['turn', 'inline']], ['source_prompt', 'Source prompt', 'text'],
];
const sr = [['creativity', 'Creativity (0–8)'], ['one_step_t', 'Timestep'], ['overlap', 'Tile overlap']];
const groups = {
  'Stable Diffusion': [
    ['sampler', 'Sampler', ['euler', 'euler_a', 'euler_trailing', 'euler_a_trailing', 'lcm']],
    ['prompt_syntax', 'Prompt syntax', ['plain', 'compel', 'compel-truncate']],
  ],
  'Qwen Image': [['background', 'Background', ['auto', 'transparent', 'opaque']], ['true_cfg_scale', 'True CFG scale']],
  'MOSS-Image': moss,
  'Nemotron': nemo,
};
</script>

<template>
  <details class="more">
    <summary>{{ props.upscale ? 'Tile settings' : 'Pipeline settings' }}</summary>
    <p v-if="props.upscale" class="hint">Choose either creativity or a specific timestep.</p>
    <label v-else-if="!sd" class="block">Options for
      <select class="field" v-model="family" @change="options = {}">
        <option value="">Use defaults</option>
        <option v-for="(_, name) in groups" :key="name">{{ name }}</option>
      </select>
    </label>
    <label v-for="[key, label, type] in props.upscale ? sr : sd ? groups['Stable Diffusion'].filter(([key]) => key !== 'sampler') : groups[family]" :key="key" class="block">{{ label }}
      <select v-if="Array.isArray(type)" class="field" v-model="options[key]">
        <option value="">Default</option><option v-for="item in type" :key="item">{{ item }}</option>
      </select>
      <input v-else-if="type === 'text'" type="text" class="field" v-model.trim="options[key]" />
      <input v-else type="number" step="any" class="field" v-model="options[key]" />
    </label>
    <template v-if="family === 'Stable Diffusion'">
      <SdxlSizeHints v-if="props.xl" v-model="options" />
      <p class="hint"><template v-if="!sd">Euler ancestral (euler_a) adds fresh noise each step. Use trailing timesteps for distillations such as SDXL-Lightning. Choose lcm with an LCM-LoRA for four steps at guidance 1. </template>Compel supports weighted prompts such as (red fox)1.3.</p>
      <template v-if="props.editing">
        <label class="block">Image guidance (InstructPix2Pix only)
          <input type="number" min="0" step="any" class="field" placeholder="1.5" v-model="options.image_guidance" />
        </label>
        <p class="hint">Controls how closely an instruction edit follows its source. Requires guidance above 1 and image guidance of at least 1. Leave blank for other models.</p>
      </template>
    </template>
  </details>
</template>
