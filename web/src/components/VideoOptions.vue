<script setup>
// Fields not shared with the avatar pipelines. Empty settings leave the
// checkpoint's defaults intact, including the LTX stage and guidance presets.
import { reactive, ref } from 'vue';
import { appendMedia } from '../lib/files.js';
import MediaInput from './MediaInput.vue';

const props = defineProps({ pipeline: String, media: Boolean });
const fields = reactive({});
const soundtrack = ref(null);
const retake = ref(null);
const dub = ref(null);
const refs = ref([]);
const mask = ref(null);
const output = ref('');
const regenerate = ref('both');
const motion = [
  ['motion_scale', 'Motion scale'], ['stg_scale', 'STG scale'], ['stg_layers', 'STG layers', '20,21,22'],
  ['guidance_until', 'Guide until'], ['ref_image_edge', 'Reference edge (px)'],
];
const guidance = [
  ['cfg', 'Video CFG'], ['stg', 'Video STG'], ['stg_blocks', 'Video blocks', 'all, none or indices'],
  ['rescale', 'Video rescale'], ['modality', 'Video modality'], ['skip_step', 'Video skip step'],
  ['audio_cfg', 'Audio CFG'], ['audio_stg', 'Audio STG'], ['audio_stg_blocks', 'Audio blocks', 'all, none or indices'],
  ['audio_rescale', 'Audio rescale'], ['audio_modality', 'Audio modality'], ['audio_skip_step', 'Audio skip step'],
];

function apply(form) {
  const options = { ...fields };
  if (options.frames || retake.value) form.delete('seconds');
  if (props.pipeline === 'ltx') {
    if (output.value === 'audio') form.append('audio_only', 'true');
    if (output.value === 'silent') form.append('audio', 'false');
    if (soundtrack.value) appendMedia(form, 'audio_input', soundtrack.value);
    else { delete options.audio_start; delete options.audio_max_duration; }
    if (retake.value) {
      if (!(Number(options.retake_end) > Number(options.retake_start || 0))) throw new Error('Choose a retake end time after the start.');
      appendMedia(form, 'video_input', retake.value);
      form.append('regenerate_audio', regenerate.value !== 'video');
      form.append('regenerate_video', regenerate.value !== 'audio');
    } else { delete options.retake_start; delete options.retake_end; }
    if (dub.value) appendMedia(form, 'dubit', dub.value);
    else delete options.dubit_strength;
    if (refs.value.length) {
      for (const f of refs.value) appendMedia(form, 'video_conditioning[]', f);
      if (mask.value) appendMedia(form, 'conditioning_attention_mask', mask.value);
    } else {
      for (const key of ['video_conditioning_strength', 'conditioning_attention_strength', 'stage2_ic_lora', 'tile', 'tile_width', 'tile_height']) delete options[key];
    }
  }
  if (props.pipeline === 'magi2-preview' && !options.refine) delete options.refiner_steps;
  for (const [key, value] of Object.entries(options)) {
    if (value !== '' && value !== null && value !== false) form.append(key, String(value));
  }
}

defineExpose({ apply });
</script>

<template>
  <template v-if="pipeline === 'ltx'">
    <label class="block">Output
      <select class="field" v-model="output">
        <option value="">Model default</option><option value="silent">Silent video</option><option value="audio">Audio only (LTX-2.5)</option>
      </select>
    </label>
    <template v-if="media">
      <MediaInput target="soundtrack" label="Soundtrack" accept="audio" v-model="soundtrack" />
      <template v-if="soundtrack">
        <label class="inline">Audio start (s) <input class="num" type="number" min="0" step="any" v-model="fields.audio_start" /></label>
        <label class="inline">Audio duration (s) <input class="num" type="number" min="0" step="any" v-model="fields.audio_max_duration" /></label>
      </template>
      <details class="more" :open="!!retake">
        <summary>Retake a section</summary>
        <MediaInput target="retake" label="Source video" accept="video" v-model="retake" />
        <template v-if="retake">
          <label class="inline">Start (s) <input class="num" type="number" min="0" step="any" placeholder="0" v-model="fields.retake_start" /></label>
          <label class="inline">End (s) <input class="num" type="number" min="0" step="any" required v-model="fields.retake_end" /></label>
          <label class="inline">Replace
            <select v-model="regenerate"><option value="both">Both tracks</option><option value="video">Video</option><option value="audio">Audio</option></select>
          </label>
        </template>
      </details>
      <details class="more">
        <summary>Reference video and dubbing</summary>
        <p class="hint">Use the matching IC-LoRA or DubIt adapter on LTX-2.3.</p>
        <MediaInput label="Conditioning videos" accept="video" multiple v-model="refs" />
        <template v-if="refs.length">
          <label class="block">Reference strengths<input class="field" placeholder="0 to 1, one or a comma list" v-model.trim="fields.video_conditioning_strength" /></label>
          <MediaInput label="Attention mask" accept="video" v-model="mask" />
          <label class="inline">Attention strength <input class="num" type="number" min="0" max="1" step="any" v-model="fields.conditioning_attention_strength" /></label>
          <label class="inline"><input type="checkbox" v-model="fields.stage2_ic_lora" /> Use IC-LoRA in stage two</label>
          <label class="inline"><input type="checkbox" v-model="fields.tile" /> Use spatial tiles</label>
          <template v-if="fields.tile">
            <label class="inline">Tile width <input class="num" type="number" min="1" v-model="fields.tile_width" /></label>
            <label class="inline">Tile height <input class="num" type="number" min="1" v-model="fields.tile_height" /></label>
          </template>
        </template>
        <MediaInput label="DubIt video" accept="video" v-model="dub" />
        <label v-if="dub" class="inline">DubIt strength <input class="num" type="number" min="0" max="1" step="any" v-model="fields.dubit_strength" /></label>
      </details>
    </template>
    <details class="more">
      <summary>Frame rate and sampling</summary>
      <label class="inline">Frames per second <input class="num" type="number" min="1" step="any" v-model="fields.fps" /></label>
      <label class="inline">Frame count <input class="num" type="number" min="1" max="1441" placeholder="Auto" v-model="fields.frames" /></label>
      <p class="hint">A frame count overrides the duration in seconds.</p>
      <label class="inline"><input type="checkbox" v-model="fields.hq" /> High quality preset</label>
      <label class="inline"><input type="checkbox" v-model="fields.enhance_prompt" /> Enhance prompt</label>
      <label class="inline"><input type="checkbox" v-model="fields.one_stage" /> One stage</label>
      <label class="inline">Temporal upscaling rounds <input class="num" type="number" min="0" max="2" v-model="fields.temporal_upscale" /></label>
      <label class="inline">Input image CRF <input class="num" type="number" min="0" max="51" v-model="fields.image_crf" /></label>
      <label class="inline">Sampler <select v-model="fields.sampler"><option value="">Auto</option><option>euler</option><option>res2s</option></select></label>
      <label class="inline">Noise <select v-model="fields.noise"><option value="">Auto</option><option>oxinfer</option><option>torch</option></select></label>
      <label class="inline">Refine audio <select v-model="fields.refine_audio"><option value="">Auto</option><option value="true">Yes</option><option value="false">No</option></select></label>
      <label class="inline">Eta <input class="num" type="number" step="any" v-model="fields.eta" /></label>
      <label class="block">Stage one sigmas<input class="field" v-model.trim="fields.sigmas" placeholder="Comma-separated values" /></label>
      <label class="block">Stage two sigmas<input class="field" v-model.trim="fields.stage2_sigmas" placeholder="Comma-separated values" /></label>
      <label class="block">Distilled LoRA strengths<input class="field" v-model.trim="fields.distilled_lora_strengths" placeholder="Stage one, stage two" /></label>
    </details>
    <details class="more">
      <summary>Guidance</summary>
      <label class="block">Negative prompt<textarea class="field" rows="2" v-model="fields.negative_prompt"></textarea></label>
      <label class="inline">Guidance <select v-model="fields.guidance"><option value="">Auto</option><option>on</option><option>off</option></select></label>
      <label class="inline" v-for="[key, label, hint] in guidance" :key="key">{{ label }}
        <input v-if="hint" class="field" type="text" :placeholder="hint" v-model.trim="fields[key]" />
        <input v-else class="num" type="number" step="any" v-model="fields[key]" />
      </label>
    </details>
  </template>
  <template v-else-if="pipeline === 'magi2-preview'">
    <label class="block">Negative prompt<textarea class="field" rows="2" v-model="fields.negative_prompt"></textarea></label>
    <label class="block">Refinement size (optional)<input class="field" type="text" v-model.trim="fields.refine" placeholder="1920x1088" /></label>
    <label v-if="fields.refine" class="inline">Refiner steps <input class="num" type="number" min="1" max="200" v-model="fields.refiner_steps" placeholder="5" /></label>
  </template>
  <details v-else-if="pipeline === 'h3'" class="more">
    <summary>Frames and motion guidance</summary>
    <label class="inline">Frame count <input class="num" type="number" min="1" max="1441" placeholder="Auto" v-model="fields.frames" /></label>
    <p class="hint">A frame count overrides the duration in seconds.</p>
    <label class="block">Still prompt<textarea class="field" rows="2" v-model="fields.still_prompt"></textarea></label>
    <label class="inline" v-for="[key, label, hint] in motion" :key="key">{{ label }}
      <input v-if="hint" class="field" type="text" :placeholder="hint" v-model.trim="fields[key]" />
      <input v-else class="num" type="number" step="any" v-model="fields[key]" />
    </label>
  </details>
</template>
