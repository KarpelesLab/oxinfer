<script setup>
// Only send nonempty settings. Local model names and cluster aliases may
// conceal the pipeline family, so let the user choose the advanced controls.
import { ref } from 'vue';
const props = defineProps({ upscale: Boolean });
const options = defineModel();
const family = ref('');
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
  'Stable Diffusion': [['prompt_syntax', 'Prompt syntax', ['plain', 'compel', 'compel-truncate']]],
  'Qwen Image': [['background', 'Background', ['auto', 'transparent', 'opaque']], ['true_cfg_scale', 'True CFG scale']],
  'MOSS-Image': moss,
  'Nemotron': nemo,
};
</script>

<template>
  <details class="more">
    <summary>{{ props.upscale ? 'Tile settings' : 'Pipeline settings' }}</summary>
    <p v-if="props.upscale" class="hint">Choose either creativity or a specific timestep.</p>
    <label v-else class="block">Options for
      <select class="field" v-model="family" @change="options = {}">
        <option value="">Use defaults</option>
        <option v-for="(_, name) in groups" :key="name">{{ name }}</option>
      </select>
    </label>
    <label v-for="[key, label, type] in props.upscale ? sr : groups[family]" :key="key" class="block">{{ label }}
      <select v-if="Array.isArray(type)" class="field" v-model="options[key]">
        <option value="">Default</option><option v-for="item in type" :key="item">{{ item }}</option>
      </select>
      <input v-else-if="type === 'text'" type="text" class="field" v-model.trim="options[key]" />
      <input v-else type="number" step="any" class="field" v-model="options[key]" />
    </label>
  </details>
</template>
