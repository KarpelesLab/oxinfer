<script setup>
import MediaJobOption from './MediaJobOption.vue';
import SettingsPanel from './SettingsPanel.vue';
import WorldView from './WorldView.vue';
import FileSource from './FileSource.vue';
import { mediaUrl, releaseUrl } from '../lib/files.js';
// Depth and OCR use the same file picker and authenticated upload. Changing
// the input, model or settings detaches the previous request and its result.
import { computed, inject, onBeforeUnmount, reactive, ref, shallowRef, watch } from 'vue';
import { store, documentKind, modelsOf } from '../lib/native.js';
import { inspect, visionForm, visionResult } from '../lib/vision.js';
import ModelPicker from './ModelPicker.vue';
import DepthResult from './DepthResult.vue';
import TextJobResult from './TextJobResult.vue';
import DocumentView from './DocumentView.vue';

const props = defineProps({ kind: { type: String, required: true } });
const emit = defineEmits(['manage', 'busy']);
const ocr = props.kind === 'ocr';
const model = computed({ get: () => store.chosen[props.kind] || '', set: (v) => (store.chosen[props.kind] = v) });
const document = computed(() => ocr && documentKind(modelsOf('ocr').find(m => m.id === model.value)));
function initialInput() {
  const incoming = inject('openingFile', null)?.value;
  if (incoming?.target === 'panorama') return 'world';
  return incoming?.target === 'depth' && incoming.file.type.startsWith('video/') ? 'video' : 'image';
}
const inputType = ref(initialInput());
const video = computed(() => inputType.value === 'video');
const world = computed(() => inputType.value === 'world');
const file = shallowRef(null);
const preview = ref('');
const page = reactive({ plain: false, structure: true, dpi: '', det_long_side: '', det_thresh: '', det_merge: '' });
const focal = ref('');
const exif = ref(true);
const includeDepth = ref(false);
const clip = reactive({ response_format: 'mp4', mode: 'buffered', window: 16, overlap: 4 });
const options = computed(() => {
  if (ocr) return {
    plain: page.plain, det_long_side: page.det_long_side, det_thresh: page.det_thresh, det_merge: page.det_merge,
    structure: !page.plain && page.structure, dpi: !page.plain && page.structure ? page.dpi : '',
  };
  if (video.value) return {
    focal_px: focal.value, mode: clip.mode, window: clip.window, overlap: clip.mode === 'buffered' ? clip.overlap : '',
    response_format: clip.response_format,
  };
  return { focal_px: focal.value, exif: exif.value, include_depth: includeDepth.value };
});
const result = shallowRef(null);
const error = ref('');
const busy = ref(false);
const background = ref(null);
if (ocr) watch(busy, (v) => emit('busy', v));
let controller;

function clear() {
  background.value?.detach();
  controller?.abort();
  controller = null;
  busy.value = false;
  result.value = null;
  error.value = '';
}

watch(inputType, () => { file.value = null; clear(); });
watch(file, (f, _, cleanup) => {
  const url = f && mediaUrl(f);
  preview.value = url || '';
  if (url) cleanup(() => releaseUrl(url));
});
watch([model, file, options], clear);
onBeforeUnmount(clear);

async function run() {
  if (!file.value || !model.value || busy.value || background.value?.ready === false) return;
  clear();
  busy.value = true;
  controller = new AbortController();
  const { signal } = controller;
  try {
    const kind = video.value ? 'video' : props.kind;
    if (background.value?.enabled) {
      const form = visionForm(model.value, file.value, options.value);
      const format = options.value.response_format;
      await background.value.submit(form, signal, v => { result.value = visionResult(store.api, kind, v, format); });
      return;
    }
    const data = await inspect(store.api, kind, model.value, file.value, options.value, signal);
    if (!signal.aborted) result.value = data;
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
  <DocumentView v-if="document" v-model="model" :kind="document" :key="document"
    @manage="emit('manage')" @busy="emit('busy', $event)" />
  <main v-else class="layout">
    <SettingsPanel :summary="model" :required="!model" :key="kind">
      <ModelPicker v-model="model" :kind="kind" :title="ocr ? 'OCR model' : 'Depth model'" @manage="emit('manage')" />
      <section v-if="world">
        <h2>3D panorama</h2>
        <p class="hint">Depth Pro estimates distances from twelve overlapping views of the panorama. You can also load a saved radial depth map.</p>
      </section>
      <section v-else aria-labelledby="vision-settings">
        <h2 id="vision-settings">Settings</h2>
        <form id="vision-form" @submit.prevent="run">
          <template v-if="ocr">
            <label class="inline"><input v-model="page.plain" type="checkbox" /> Plain recognition</label>
            <p class="hint">Skip automatic rotation, reading order and cleanup.</p>
            <template v-if="!page.plain">
              <label class="inline"><input v-model="page.structure" type="checkbox" /> Document structure</label>
              <p class="hint">For Markdown and tables, load the model with <code>layoutnet=1</code>.</p>
              <label v-if="page.structure" class="inline">Page DPI <input v-model="page.dpi" class="num" type="number" min="1" max="10000" step="any" placeholder="auto" /></label>
            </template>
            <details class="more">
              <summary>Text detection</summary>
              <label class="inline">Long side (px) <input v-model="page.det_long_side" class="num" type="number" min="32" max="16384" placeholder="auto" /></label>
              <label class="inline">Threshold <input v-model="page.det_thresh" class="num" type="number" min="0" max="1" step="any" placeholder="auto" /></label>
              <label class="inline">Merge gap <input v-model="page.det_merge" class="num" type="number" min="0" step="any" placeholder="auto" /></label>
              <p class="hint">Merge boxes within this many line heights. Set to 0 to keep them separate.</p>
            </details>
          </template>
          <template v-else>
            <label class="inline">Focal length (px) <input v-model="focal" class="num" type="number" min="0" step="any" placeholder="auto" /></label>
            <p v-if="focal !== '' && focal <= 0" class="error" role="alert">Enter a positive focal length or leave it blank.</p>
            <template v-if="video">
              <p class="hint">Leave blank to estimate from the first window.</p>
              <label class="block">Output
                <select v-model="clip.response_format" class="field">
                  <option value="mp4">Color preview (MP4)</option>
                  <option value="json">Per-frame statistics (JSON)</option>
                  <option value="f32">Depth in meters (float32)</option>
                </select>
              </label>
              <p v-if="clip.response_format === 'f32'" class="hint">Large download. Each frame uses four bytes per pixel.</p>
              <label class="block">Processing
                <select v-model="clip.mode" class="field">
                  <option value="buffered">Buffered (overlapping clips)</option>
                  <option value="unbuffered">Unbuffered (past frames only)</option>
                </select>
              </label>
              <label class="inline">Window (frames) <input v-model="clip.window" type="number" class="num" min="1" required /></label>
              <label v-if="clip.mode === 'buffered'" class="inline">Overlap (frames) <input v-model="clip.overlap" type="number" class="num" min="0" :max="clip.window - 1" required /></label>
            </template>
            <template v-else>
              <label class="inline"><input v-model="exif" type="checkbox" :disabled="focal !== ''" /> Use EXIF focal length</label>
              <p class="hint">The model estimates the focal length if none is available.</p>
              <label class="inline"><input v-model="includeDepth" type="checkbox" /> Include per-pixel distances</label>
              <p class="hint">Inspect pixels and save depth in meters as float32. Adds four bytes per pixel before encoding.</p>
            </template>
          </template>
        </form>
      </section>
    </SettingsPanel>
    <section class="pane" :aria-label="ocr ? 'Optical character recognition' : 'Depth estimation'">
      <div class="stack">
        <h2>{{ ocr ? 'Read text from an image' : world ? 'Export a 3D panorama' : 'Estimate depth' }}</h2>
        <div v-if="!ocr && (store.info?.features?.media || store.info?.features?.world)" class="modes" role="group" aria-label="Input type">
          <button type="button" :aria-pressed="inputType === 'image'" @click="inputType = 'image'">Image</button>
          <button v-if="store.info.features.media" type="button" :aria-pressed="video" @click="inputType = 'video'">Video</button>
          <button v-if="store.info.features.world" type="button" :aria-pressed="world" @click="inputType = 'world'">3D panorama</button>
        </div>
        <WorldView v-if="world" :model="model" />
        <template v-else>
          <label class="block">{{ video ? 'Video file' : 'Image file' }}
            <input :key="video" type="file" :accept="video ? '.mp4,.m4v,.mov,.mkv,.webm,.avi' : 'image/png,image/jpeg,image/webp,image/gif,image/bmp'" @change="file = $event.target.files[0] || null" />
          </label>
          <FileSource :target="kind" :accept="video ? 'video' : 'image'" @pick="file = $event" />
          <p v-if="file?.file_id" class="hint">{{ file.name }}</p>
          <MediaJobOption v-if="store.api.files.enabled" ref="background" :text-output="ocr" :model="model" :disabled="busy" :key="inputType"
            :endpoint="ocr ? 'v1/ocr' : video ? 'v1/videos/depth' : 'v1/images/depth'" />
          <div class="row">
            <button class="primary" type="submit" form="vision-form" :disabled="!model || !file || busy || background?.ready === false || (focal !== '' && focal <= 0)">
              {{ busy ? 'Processing…' : ocr ? 'Read text' : 'Estimate depth' }}
            </button>
            <button v-if="busy" type="button" class="link" @click="clear">Cancel</button>
          </div>
          <p v-if="!model" class="hint">Choose a model such as {{ ocr ? 'llamaindex/OCRia-nano-1, baidu/Unlimited-OCR-2 or baidu/Unlimited-SVG' : 'apple/DepthPro2-S' }}.</p>
          <p v-if="error" role="alert" class="error">{{ error }}</p>
          <TextJobResult v-if="result && ocr" :data="result" :image="preview" ocr />
          <DepthResult v-else-if="result" :data="result" :format="video ? clip.response_format : 'image'" />
          <video v-else-if="preview && video" :src="preview" controls playsinline />
          <img v-else-if="preview" :src="preview" alt="Selected input" />
        </template>
      </div>
    </section>
  </main>
</template>

<style scoped>
.stack { grid-template-columns: minmax(0, 1fr); }
.modes { justify-self: start; }
video, img { max-height: 50vh; max-width: 100%; }
input[type=file] { min-width: 0; max-width: 100%; }
</style>
