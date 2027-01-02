<script setup>
// Keep the user's image out of the canvas. The canvas holds only the painted
// alpha channel. Undo stores strokes, avoiding a full bitmap per pointer event.
import { onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue';

const props = defineProps({ image: { type: Object, required: true }, mask: Object });
const emit = defineEmits(['apply', 'close']);
const { width, height } = props.image;
const dialog = ref(null);
const canvas = ref(null);
const error = ref('');
const ready = ref(false);
const exporting = ref(false);
const erase = ref(false);
const preview = ref(false);
const shortest = Math.min(width, height);
const diameter = ref(Math.max(1, Math.round(shortest / 10)));
const cursor = shallowRef(null);
const operations = [];
const index = ref(0);
const length = ref(0);
let base, ctx, stroke, pointer;
const orange = '#ff631f';

onMounted(async () => {
  dialog.value.showModal();
  try {
    const surface = canvas.value;
    ctx = surface.getContext('2d');
    ctx.lineCap = 'round';
    if (props.mask) {
      const img = new Image();
      img.src = props.mask.url;
      await img.decode();
      if (!canvas.value) return;
      ctx.drawImage(img, 0, 0, width, height);
      const pixels = ctx.getImageData(0, 0, width, height);
      const p = pixels.data;
      for (let i = 0; i < p.length; i += 4) {
        p[i + 3] = (p[i] + p[i + 1] + p[i + 2]) / 3;
        p[i] = 255;
        p[i + 1] = 99;
        p[i + 2] = 31;
      }
      ctx.putImageData(pixels, 0, 0);
      base = await createImageBitmap(surface);
      if (!canvas.value) base.close();
    }
    ready.value = true;
  } catch {
    error.value = 'Could not open the mask. Check that the file is still available or remove it to start again.';
  }
});

onBeforeUnmount(() => base?.close());
watch(() => [props.image, props.mask], () => dialog.value.close());

function draw(op, i) {
  const p = op.points[i];
  ctx.globalCompositeOperation = op.erase ? 'destination-out' : 'source-over';
  ctx.beginPath();
  if (!i) {
    ctx.arc(p.x, p.y, op.width / 2, 0, Math.PI * 2);
    ctx.fillStyle = orange;
    ctx.fill();
  } else {
    const from = op.points[i - 1];
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(p.x, p.y);
    ctx.lineWidth = op.width;
    ctx.strokeStyle = orange;
    ctx.stroke();
  }
}

function render(op) {
  if (op === 'clear') ctx.clearRect(0, 0, width, height);
  else if (op === 'invert') {
    ctx.globalCompositeOperation = 'xor';
    ctx.fillStyle = orange;
    ctx.fillRect(0, 0, width, height);
  } else {
    for (let i = 0; i < op.points.length; i++) draw(op, i);
  }
}

function apply(op) {
  if (!ready.value || stroke || exporting.value) return;
  operations.length = index.value;
  length.value = index.value = operations.push(op);
  render(op);
}

function jump(n) {
  if (stroke || exporting.value || n < 0 || n > length.value) return;
  ctx.clearRect(0, 0, width, height);
  ctx.globalCompositeOperation = 'source-over';
  if (base) ctx.drawImage(base, 0, 0);
  for (let i = 0; i < n; i++) render(operations[i]);
  index.value = n;
}

function locate(e) {
  const r = canvas.value.getBoundingClientRect();
  return { x: (e.clientX - r.left) * width / r.width, y: (e.clientY - r.top) * height / r.height };
}

function start(e) {
  if (stroke || e.button !== 0 || !ready.value || exporting.value) return;
  canvas.value.setPointerCapture(e.pointerId);
  pointer = e.pointerId;
  cursor.value = locate(e);
  const op = { points: [cursor.value], erase: erase.value, width: diameter.value };
  apply(op);
  stroke = op;
}

function move(e) {
  if (stroke && e.pointerId !== pointer) return;
  cursor.value = locate(e);
  if (stroke) draw(stroke, stroke.points.push(cursor.value) - 1);
}

function finish(e) {
  if (pointer !== e.pointerId) return;
  if (e.type === 'pointerup') move(e);
  stroke = pointer = null;
  if (e.pointerType === 'touch') cursor.value = null;
}

function key(e) {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    jump(index.value + (e.shiftKey ? 1 : -1));
    return;
  }
  if (e.target !== canvas.value || stroke) return;
  const p = cursor.value || { x: width / 2, y: height / 2 };
  const step = e.shiftKey ? 1 : Math.max(1, diameter.value / 2);
  const dx = { ArrowLeft: -step, ArrowRight: step }[e.key];
  const dy = { ArrowUp: -step, ArrowDown: step }[e.key];
  if (dx || dy) {
    cursor.value = { x: Math.max(0, Math.min(width, p.x + (dx || 0))), y: Math.max(0, Math.min(height, p.y + (dy || 0))) };
  } else if (e.key === ' ') {
    cursor.value = p;
    apply({ points: [p], erase: erase.value, width: diameter.value });
  } else return;
  e.preventDefault();
}

async function output(save) {
  if (!ready.value || stroke || exporting.value) return;
  exporting.value = true;
  try {
    const out = document.createElement('canvas');
    out.width = width;
    out.height = height;
    const target = out.getContext('2d');
    target.drawImage(canvas.value, 0, 0);
    target.globalCompositeOperation = 'source-in';
    target.fillStyle = 'white';
    target.fillRect(0, 0, width, height);
    target.globalCompositeOperation = 'destination-over';
    target.fillStyle = 'black';
    target.fillRect(0, 0, width, height);
    const blob = await new Promise(resolve => out.toBlob(resolve, 'image/png'));
    if (!blob) throw new Error();
    if (!dialog.value?.open) return;
    if (save) {
      const link = document.createElement('a');
      const url = link.href = URL.createObjectURL(blob);
      link.download = 'mask.png';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } else {
      emit('apply', blob);
      dialog.value.close();
    }
  } catch {
    error.value = 'Could not make a mask PNG. Try a smaller input image.';
  } finally {
    exporting.value = false;
  }
}
</script>

<template>
  <dialog ref="dialog" aria-labelledby="paint-heading" @close="emit('close')" @keydown="key">
    <h2 id="paint-heading">Paint a mask</h2>
    <p class="hint">Paint over the area to replace. The selection appears in orange. With the canvas focused, use the arrow keys to move and Space to paint.</p>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
    <div class="mask-tools">
      <button type="button" :class="erase ? 'quiet' : 'primary'" :aria-pressed="!erase" @click="erase = false">Paint</button>
      <button type="button" :class="erase ? 'primary' : 'quiet'" :aria-pressed="erase" @click="erase = true">Erase</button>
      <label class="size">Brush
        <input type="range" aria-label="Brush diameter" min="1" :max="shortest" v-model.number="diameter" />
        <span>{{ diameter }} px</span>
      </label>
      <button type="button" class="link" :disabled="!index" @click="jump(index - 1)">Undo</button>
      <button type="button" class="link" :disabled="index === length" @click="jump(index + 1)">Redo</button>
      <button type="button" class="link" :disabled="!ready" @click="apply('invert')">Invert</button>
      <button type="button" class="link" :disabled="!ready" @click="apply('clear')">Clear</button>
    </div>
    <div class="board" :class="{ preview }" :style="{ '--ratio': width / height }">
      <img v-show="!preview" :src="image.url" alt="" draggable="false" />
      <canvas ref="canvas" :width="width" :height="height" tabindex="0" aria-label="Mask canvas"
        @pointerdown.prevent="start" @pointermove="move" @pointerup="finish" @pointercancel="finish" @lostpointercapture="finish"
        @pointerleave="cursor = null" @blur="cursor = null"></canvas>
      <span v-if="cursor" class="ring" :style="{
        left: cursor.x * 100 / width + '%', top: cursor.y * 100 / height + '%',
        width: diameter * 100 / width + '%', height: diameter * 100 / height + '%',
      }"></span>
    </div>
    <div class="mask-tools">
      <label><input type="checkbox" v-model="preview" /> Mask only · {{ width }} × {{ height }}</label>
      <button type="button" class="link" :disabled="!ready || exporting" @click="output(true)">Save mask PNG</button>
      <div class="choices">
        <button type="button" class="quiet" @click="dialog.close()">Cancel</button>
        <button type="button" class="primary" :disabled="!ready || exporting || (!mask && !index)" @click="output(false)">Apply mask</button>
      </div>
    </div>
  </dialog>
</template>

<style scoped>
dialog { width: min(65rem, calc(100vw - 1rem)); padding: clamp(.75rem, 2vw, 1.4rem); }
h2 { margin-bottom: .25rem; }
.hint { margin: 0; }
.mask-tools { display: flex; gap: .5rem .8rem; flex-wrap: wrap; align-items: center; margin-top: .8rem; }
.mask-tools button { margin: 0; }
.size { display: flex; gap: .5rem; align-items: center; flex: 1 1 13rem; }
.size input { flex: 1; min-width: 3rem; }
.size span { min-width: 4rem; font-variant-numeric: tabular-nums; }
.choices { display: flex; flex-wrap: wrap; gap: .6rem; margin-left: auto; }
.board { isolation: isolate; position: relative; overflow: hidden; background: #151515;
  width: min(100%, max(14rem, calc(100dvh - 18rem)) * var(--ratio)); margin: .8rem auto 0; }
.board:focus-within { outline: 2px solid var(--copper); outline-offset: 2px; }
img, canvas { display: block; width: 100%; }
img { position: absolute; inset: 0; height: 100%; }
canvas { opacity: .62; cursor: crosshair; touch-action: none; }
.preview { background: black; }
.preview canvas { filter: grayscale(1) brightness(3); opacity: 1; }
.ring { pointer-events: none; position: absolute; transform: translate(-50%, -50%);
  border-radius: 50%; border: 1px solid white; box-shadow: 0 0 0 1px black, inset 0 0 0 1px black; }
</style>
