<script setup>
import { computed } from 'vue';
import { hiresDefaults, legacySamplers, samplerHelp, samplerLabel } from '../lib/stableDiffusion.js';

const fields = defineModel({ required: true });
const props = defineProps({
  sd: { type: Object, required: true }, plan: { type: Object, required: true },
  native: Boolean, editing: Boolean, disabled: Boolean, width: Number, height: Number,
});
const help = computed(() => fields.value.sampler.endsWith('_trailing')
  ? 'Trailing starts at the final training timestep, as some few-step models expect.'
  : samplerHelp[fields.value.sampler]);
</script>

<template>
  <fieldset class="stable" :disabled="disabled">
    <legend class="sr-only">Stable Diffusion settings</legend>
    <label class="block">Sampler
      <select class="field" v-model="fields.sampler">
        <option v-if="native" value="">Model default</option>
        <option v-for="id in sd.samplers || legacySamplers" :key="id" :value="id">{{ samplerLabel(id) }}</option>
      </select>
    </label>
    <p v-if="help" class="hint">{{ help }}</p>
    <template v-if="sd.clip_skip_max">
      <label class="inline">CLIP skip
        <input v-model.number="fields.clip_skip" class="num" type="number" min="1" :max="sd.clip_skip_max" placeholder="1" />
      </label>
      <p class="hint">Use 1 for the final CLIP layer<template v-if="sd.clip_skip_max >= 2"> or 2 for the previous layer</template>. This affects both prompts.</p>
    </template>
    <template v-if="sd.hires_fix">
      <label class="inline"><input type="checkbox" :checked="!editing && fields.hires_fix" :disabled="editing" @change="fields.hires_fix = $event.target.checked" /> Hires fix</label>
      <p v-if="editing" class="hint">Hires fix applies only when generating from text. Remove the input image to use it.</p>
      <p v-else-if="!fields.hires_fix" class="hint">Enlarge the first image and refine it in a second pass.</p>
      <template v-else>
        <p class="hint">The second pass reuses the prompt, seed, sampler, guidance, CLIP skip and LoRAs. Larger images use more time and memory.</p>
        <label class="inline">Hires scale <input v-model.number="fields.hires_scale" type="number" class="num" min="1" max="4" step="any" /></label>
        <label class="inline">Hires strength <input v-model.number="fields.hires_strength" type="number" class="num" min="0" max="1" step="any" /></label>
        <label class="inline">Hires steps <input v-model.number="fields.hires_steps" type="number" class="num" min="1" max="200" /></label>
        <p class="hint">Lower strength keeps the first image closer to its original appearance. Strength sets the fraction of steps to run.</p>
        <div v-if="!plan.error" class="estimate" role="status">
          <strong v-if="plan.target">{{ width }} × {{ height }} → {{ plan.target.width }} × {{ plan.target.height }}</strong>
          <strong v-else>Model size × {{ fields.hires_scale }}</strong>
          <span>Rounded to multiples of {{ sd.size_multiple || 64 }} pixels</span>
          <span>Second pass · {{ plan.denoise }} of {{ fields.hires_steps }} steps</span>
        </div>
        <button class="link" type="button" @click="Object.assign(fields, hiresDefaults)">Reset hires settings</button>
      </template>
    </template>
    <p v-if="plan.error" class="error" role="alert">{{ plan.error }}</p>
  </fieldset>
</template>

<style scoped>
.stable { min-width: 0; min-inline-size: 0; border: 0; padding: 0; margin: .6rem 0; }
.block { grid-template-columns: minmax(0, 1fr); }
.field { min-width: 0; }
.estimate { display: grid; gap: .25rem; background: var(--surface); border-left: .2rem solid var(--verdigris);
  padding: .5rem .7rem; margin: .45rem 0; font-size: .92rem; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.estimate strong { font-size: 1rem; }
</style>
