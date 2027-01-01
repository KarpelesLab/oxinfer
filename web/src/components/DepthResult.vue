<script setup>
import { mediaUrl, releaseUrl } from '../lib/files.js';
import { computed, onBeforeUnmount, ref } from 'vue';
import { depthAt, fetchDepth } from '../lib/vision.js';
import { fmtBytes, saveBlob, store } from '../lib/native.js';

const props = defineProps({ data: { type: Object, required: true }, format: { type: String, required: true } });
const controller = new AbortController();
const measurable = !!(props.data.depth || props.data.depthFile);
const loading = ref(false);
const error = ref('');
let depth = props.data.depth;
const blob = props.data instanceof Blob || props.data.file_id ? mediaUrl(props.data) : '';
onBeforeUnmount(() => { controller.abort(); if (blob) releaseUrl(blob); });
const frame = ref(1);
const stats = computed(() => props.data.per_frame?.[frame.value - 1] || props.data);
const pixel = ref(null);

async function point(event) {
  if (!measurable || loading.value) return;
  const { width, height } = props.data;
  const box = event.currentTarget.getBoundingClientRect();
  const x = Math.floor((event.clientX - box.left) * width / box.width);
  const y = Math.floor((event.clientY - box.top) * height / box.height);
  if (x < 0 || x >= width || y < 0 || y >= height) return;
  if (!depth) {
    error.value = '';
    loading.value = true;
    try {
      depth = await fetchDepth(store.api.files, props.data, controller.signal);
    } catch (e) {
      if (!controller.signal.aborted) error.value = e.message;
      return;
    } finally {
      loading.value = false;
    }
  }
  const meters = depthAt({ depth, width }, x, y);
  pixel.value = { x, y, distance: Number.isFinite(meters) ? meters.toFixed(3) + ' m' : 'infinite' };
}

function saveStats() {
  saveBlob(new Blob([JSON.stringify(props.data)], { type: 'application/json' }), 'depth.json');
}

function saveDepth() {
  saveBlob(new Blob([props.data.depth], { type: 'application/octet-stream' }), 'depth.f32');
}
</script>

<template>
  <template v-if="blob">
    <video v-if="format === 'mp4'" :src="blob" controls playsinline aria-label="Depth preview" />
    <p v-else class="hint">Each frame contains row-major float32 distances in meters, little-endian.</p>
    <a class="link" :href="blob" :download="'depth.' + format" role="status">Save {{ format === 'mp4' ? 'MP4' : 'float32 depth' }} ({{ fmtBytes(data.size) }})</a>
  </template>
  <template v-else>
    <p role="status" class="status">
      {{ data.width }} × {{ data.height }} · {{ data.seconds.toFixed(2) }} s
      <template v-if="data.frames"> · {{ data.frames }} frames at {{ data.fps.toFixed(2) }} fps</template>
    </p>
    <template v-if="format === 'image'">
      <img :src="data.png" alt="Depth preview" :class="{ measurable }" @click="point" />
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <p v-if="measurable" role="status" class="hint">
        <template v-if="loading">Reading the depth map…</template>
        <template v-else-if="pixel">Pixel ({{ pixel.x }}, {{ pixel.y }}) · {{ pixel.distance }}</template>
        <template v-else>Click the preview to measure a distance.</template>
      </p>
      <div class="row">
        <a :href="data.png" download="depth.png" class="link">Save preview</a>
        <a :href="data.png16" download="inverse-depth.png" class="link">Save 16-bit PNG</a>
        <a v-if="data.depthFile" :href="data.depthFile.download_url" download="depth.f32" class="link">Save float32 depth</a>
        <button v-else-if="data.depth" type="button" class="link" @click="saveDepth">Save float32 depth</button>
      </div>
      <p v-if="data.png16_meters_numerator != null" class="hint">For the 16-bit PNG, divide {{ data.png16_meters_numerator }} by each pixel value to get meters. Zero means infinitely far.</p>
    </template>
    <template v-else>
      <button type="button" class="link" @click="saveStats">Save per-frame JSON</button>
      <label class="block">Frame {{ frame }}
        <input v-model.number="frame" type="range" min="1" :max="data.frames" />
      </label>
    </template>
    <dl class="speed">
      <template v-if="data.focal_px != null">
        <dt>Focal length</dt><dd>{{ data.focal_px.toFixed(1) }} px ({{ data.focal_source }})</dd>
      </template>
      <template v-if="data.fov_deg">
        <dt>Field of view</dt><dd>{{ data.fov_deg[0].toFixed(1) }}° × {{ data.fov_deg[1].toFixed(1) }}°</dd>
      </template>
      <template v-if="stats.depth_p05 != null && stats.depth_p95 != null">
        <dt>Depth (5th–95th percentile)</dt><dd>{{ stats.depth_p05.toFixed(2) }}–{{ stats.depth_p95.toFixed(2) }} m</dd>
      </template>
      <template v-if="stats.far_fraction != null">
        <dt>Infinitely far</dt><dd>{{ (100 * stats.far_fraction).toFixed(1) }}%</dd>
      </template>
    </dl>
    <p v-if="data.focal_px == null" class="hint">Only relative depth is available. Enter the focal length to measure in meters.</p>
  </template>
</template>

<style scoped>
video, img { display: block; max-width: 100%; max-height: 50vh; justify-self: start; }
.measurable { cursor: crosshair; }
.row { margin-top: 0; }
</style>
