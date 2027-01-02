<script setup>
import OpenWith from './OpenWith.vue';
import SettingsPanel from './SettingsPanel.vue';
// Text-to-image with Stable Diffusion (SD 1.5 with the LCM-LoRA by default) in the same module as
// the chat, and image editing: InstructPix2Pix instruction edits ("make it snowy"; with the same
// LCM-LoRA, 4 steps), image-to-image and inpainting with a mask. With `native`, the image models
// of the oxinfer server instead (Stable Diffusion, FLUX.1, Qwen-Image, OmniGen2, ...), through
// /v1/images/generations and /v1/images/edits: the same page, another session (lib/image.js).
import { computed, defineAsyncComponent, nextTick, onActivated, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue';
import { Oxinfer, WebGpuHost, hasJspi } from '../lib/oxinfer.js';
import { cachedBytes, loadDiffusersFromFolder, loadDiffusersFromUrl, loadLoras, sourceBase, splitLoras } from '../lib/loader.js';
import { validSeed as validImageSeed } from '../lib/seed.js';
import { HttpImage, WasmImage, imageFeatures, imageSize, sizeFields, wasmImageOptions } from '../lib/image.js';
import { denoiseSteps, samplerLabel, sdDefaults, sdEditSizes, sdPlan, wasmSdInfo } from '../lib/stableDiffusion.js';
import { store, modelsOf } from '../lib/native.js';
import { expired, linkExpired, releaseUrl } from '../lib/files.js';
import { addImageResult, imageReplay, initialLayout, refreshImageLinks, resultFile } from '../lib/imageHistory.js';
import CopyText from './CopyText.vue';
import ImageOptions from './ImageOptions.vue';
import StableDiffusionSettings from './StableDiffusionSettings.vue';
import SdxlSizeHints from './SdxlSizeHints.vue';
import FileSource from './FileSource.vue';
import MediaInput from './MediaInput.vue';
import ModelPicker from './ModelPicker.vue';

const props = defineProps({
  device: { type: Object, required: true },
  auto: { type: Boolean, default: false },
  log: { type: Function, required: true },
  native: { type: Boolean, default: false },
});
const emit = defineEmits(['storage', 'manage', 'busy', 'jobs']);

const WASM_URL = `${import.meta.env.BASE_URL}oxinfer.wasm`;
// Presets carry their own sampling defaults: the LCM-LoRA makes SD 1.5 a 4-step model without
// guidance. SD-Turbo uses a single Euler ancestral step.
const PRESETS = {
  sd15: {
    repo: 'stable-diffusion-v1-5/stable-diffusion-v1-5',
    name: 'SD 1.5',
    loras: ['latent-consistency/lcm-lora-sdv1-5/pytorch_lora_weights.safetensors'],
    steps: 4,
    guidance: 1,
    sampler: 'lcm',
  },
  turbo: { repo: 'stabilityai/sd-turbo', name: 'SD-Turbo', loras: [], steps: 1, guidance: 0, ancestral: true },
  // InstructPix2Pix is a fine-tuned SD 1.5, so the SD 1.5 LCM-LoRA applies too: 4 steps instead
  // of 20 guided ones (60 UNet passes), at the cost of the image guidance (no guidance at all).
  pix2pix: {
    repo: 'timbrooks/instruct-pix2pix',
    name: 'InstructPix2Pix',
    loras: ['latent-consistency/lcm-lora-sdv1-5/pytorch_lora_weights.safetensors'],
    steps: 4,
    guidance: 1,
    sampler: 'lcm',
  },
};
const params = new URLSearchParams(location.search);

const source = ref(params.get('model') ? 'custom' : PRESETS[params.get('preset')] ? params.get('preset') : 'sd15');
const custom = ref(params.get('model') || '');
const customLora = ref(params.get('lora') || '');
// Keep a URL's ?lora= confined to the custom model as before.
const presetLora = ref('');
const loraSources = computed({
  get: () => PRESETS[source.value] ? presetLora.value : customLora.value,
  set: (v) => { if (PRESETS[source.value]) presetLora.value = v; else customLora.value = v; },
});
const loraFiles = ref([]);
const extraLoras = computed(() => [...loraSources.value.split(/[\n,]/).map((l) => l.trim()).filter(Boolean), ...loraFiles.value]);
const selectable = ref(false);
const warmBlend = ref(false);
const localLoraIds = ref([]);
const folderFiles = ref(null);
const useGpu = ref(params.get('gpu') !== '0');
const phase = ref('idle'); // idle | loading | preparing | ready | generating
const error = ref('');
const progress = reactive({ file: '', index: 0, count: 0, got: 0, size: 0, phase: '' });
const modelName = ref('');
const prompt = ref(params.get('prompt') || 'a red fox in a snowy forest, golden hour, detailed fur');
const negative = ref('');
const steps = ref(4);
const guidance = ref(1);
const sdDraft = ref(sdDefaults());
const wasmSd = ref(null);
const promptSyntax = ref('plain');
const size = ref(512);
const xl = ref(false);
const sizes = ref([256, 384, 512, 768, 1024]);
const seed = ref(params.get('seed') ?? '42');
const randomSeed = ref(params.get('seed') === null);
const step = reactive({ i: 0, n: 0 });
const result = ref(null);
const ImageJobs = defineAsyncComponent(() => import('./ImageJobs.vue'));
const background = ref(false);
const jobsOpened = ref(false);
const jobs = ref(null);
const stage = ref(null);
watch(background, enabled => {
  if (!enabled) return;
  jobsOpened.value = true;
  stage.value.scrollTop = 0;
});
const recent = ref([]);
const comparisonId = ref('');
const split = ref(50);
const numberInBatch = (entry, i) => (entry.slots?.[i] ?? i) + 1;
const compareOptions = computed(() => {
  const selected = result.value;
  if (!selected?.url) return [];
  const sameSize = recent.value.filter(item => item !== selected && item.url
    && item.width === selected.width && item.height === selected.height);
  for (const [i, image] of selected.batch?.entries() || []) {
    if (i !== (selected.batchIndex ?? 0)) sameSize.push({ ...image, id: selected.id + '.' + numberInBatch(selected, i), model: selected.model, parent: selected });
  }
  return sameSize;
});
const comparing = computed(() => compareOptions.value.find(item => String(item.id) === comparisonId.value));
const selectedLabel = computed(() => {
  const item = result.value;
  if (!item?.batch) return item?.id;
  return item.id + '.' + numberInBatch(item, item.batchIndex ?? 0);
});
function selectBatch(i) {
  const entry = result.value;
  if (comparisonId.value === entry.id + '.' + numberInBatch(entry, i)) comparisonId.value = '';
  Object.assign(entry, entry.batch[i], { batchIndex: i });
}
const resultError = ref('');
let serial = 0;
const links = new AbortController();
onBeforeUnmount(() => links.abort());
onActivated(() => {
  if (result.value) renew(result.value);
  if (comparing.value && !comparing.value.parent) renew(comparing.value);
});

async function renew(entry) {
  try {
    await refreshImageLinks(entry, store.api.files, links.signal);
    return !links.signal.aborted;
  } catch (err) {
    if (!links.signal.aborted && (result.value === entry || comparing.value === entry)) resultError.value = err.message;
    return false;
  }
}

function showResult(item) {
  result.value = item;
  comparisonId.value = '';
  resultError.value = '';
  if (item?.layers && !item.layout) item.layout = initialLayout(item.layers);
  if (item) renew(item);
}
function imageUnavailable() {
  resultError.value = 'Could not display this image. Check your connection and whether its temporary file has expired.';
}
function showJob(entry) {
  const existing = recent.value.find(item => item.jobId === entry.jobId);
  if (existing && existing.missing !== entry.missing) {
    const next = { ...entry, id: existing.id, description: existing.description, replay: existing.replay };
    recent.value = addImageResult(recent.value.filter(item => item !== existing), next);
    showResult(recent.value[0]);
    return;
  }
  if (!existing) recent.value = addImageResult(recent.value, { ...entry, id: ++serial });
  showResult(existing || recent.value[0]);
}
function dismissResult() {
  recent.value = recent.value.filter(item => item !== result.value);
  showResult(recent.value[0] || null);
}
function compareWith(e) {
  resultError.value = '';
  split.value = 50;
  comparisonId.value = e.target.value;
  if (comparing.value) renew(comparing.value.parent || comparing.value);
}

async function checkDownload(event, url) {
  const entry = result.value;
  const file = resultFile(entry, url);
  if (!file || (!linkExpired(file) && !expired(file))) return;
  event.preventDefault();
  const name = event.currentTarget.download;
  if (!await renew(entry) || result.value !== entry) return;
  const a = document.createElement('a');
  a.href = file.download_url;
  a.download = name;
  a.click();
}
const ImageLayers = defineAsyncComponent(() => import('./ImageLayers.vue'));
const layerCount = ref(4);
const resolution = ref(640);
const scale = ref(4);
const caption = ref('');
// Editing: the input image and mask ({ width, height, rgb, url }), what the model does with them.
const inputImg = ref(null);
const maskImg = ref(null);
const PaintMask = defineAsyncComponent(() => import('./PaintMask.vue'));
const painting = ref(false);
// An image and its mask may decode concurrently, in either order.
const pending = reactive({ image: null, mask: null });
const reading = computed(() => !!(pending.image || pending.mask));
const references = ref([]);
const control = ref(null);
const controlScale = ref('');
const controlMask = ref(null);
const extraControls = ref([]);
const controlStart = ref('');
const controlEnd = ref('');
const options = ref({});
const count = ref(1);
const customWidth = ref(1024);
const customHeight = ref(768);
const editSize = ref('auto');
const editWidth = ref(512);
const editHeight = ref(512);
const editKind = ref('img2img'); // img2img | inpaint | instruct
const strength = ref(0.8);
const imageGuidance = ref(1.5);
const canvas = ref(null);
let engine = null;
let gpuHost = null;
// What generates: the wasm pipeline once loaded, or the chosen model of the server.
const session = ref(null);

// ---- native: the server's image models ----
// What the server reports before the first step (waiting, downloading, loading).
const nativeStage = ref(null);
const nativeLine = computed(() => {
  const s = nativeStage.value;
  if (s?.stage === 'waiting') return 'Waiting for the model to be free…';
  if (s?.stage === 'downloading') return `Downloading ${s.file}${s.total ? `: ${Math.round((100 * s.done) / s.total)}%` : '…'}`;
  if (s?.stage === 'loading') return 'Loading the model…';
  if (features.value.upscale && step.n) return `Tile ${step.i} of ${step.n}`;
  if (step.n && step.i >= step.n) return 'Decoding the image…';
  if (step.n) return `Step ${step.i} of ${step.n}`;
  return 'Starting on the server…';
});
const nativeModel = computed({ get: () => store.chosen.image || '', set: (v) => (store.chosen.image = v) });
const current = computed(() => props.native && modelsOf('image').find((m) => m.id === nativeModel.value));
const features = computed(() => imageFeatures(props.native ? current.value : { lora_ids: localLoraIds.value }));
const sd = computed(() => props.native ? current.value?.sd || current.value?.cluster?.sd : wasmSd.value);
// The selected model may first disclose its family after being loaded.
// Keep a manually selected SD sampler when its full controls appear.
watch(() => !!sd.value, known => {
  if (known && props.native && sd.value.samplers?.includes(options.value.sampler)) {
    sdDraft.value.sampler = options.value.sampler;
    delete options.value.sampler;
  }
});
const loras = ref([]);
const availableLoras = computed(() => features.value.loraIds.filter((id) => !loras.value.some((l) => l.id === id)));
const validScale = (scale) => Number.isFinite(scale) && Math.abs(scale) <= 4;
// An adapter can disappear on a status poll. Keep it visible so the user
// can remove it before generating with a different mix.
const validLoras = computed(() => loras.value.every(({ id, scale }) => features.value.loraIds.includes(id) && validScale(scale)));

function addLora(event) {
  const id = event.target.value;
  event.target.value = '';
  if (loras.value.length < 8 && availableLoras.value.includes(id)) loras.value.push({ id, scale: 1 });
}

const type = computed(() => current.value?.control_type);
const extraSources = computed(() => !type.value && !world.value && current.value?.capabilities?.includes('image-edit') && current.value?.capabilities?.includes('text-to-image'));
const world = computed(() => current.value?.world_mode);
const layered = computed(() => features.value.layered);
const promptText = computed({
  get: () => layered.value ? caption.value : prompt.value,
  set: (v) => { if (layered.value) caption.value = v; else prompt.value = v; },
});
const validLayers = computed(() => !layered.value || (Number.isInteger(layerCount.value) && layerCount.value >= 1 && layerCount.value <= 8));
const validSeed = computed(() => !props.native || features.value.upscale || randomSeed.value || validImageSeed(seed.value));
const worldHeight = ref(960);
const trueCfg = ref('');
const inpaint = computed(() => editKind.value === 'inpaint' || features.value.requiresMask);
const masked = computed(() => world.value && (inpaint.value || maskImg.value));
const needsPrompt = computed(() => !layered.value && !features.value.upscale && (!world.value || world.value === 'text'));

if (props.native) {
  watch(features, (f) => {
    if (!f.edit) clearInput();
    else if (!f.mask) {
      pending.mask = null;
      maskImg.value = null;
    }
  });
  // Native previews share the uploaded PNG's Blob. Release the display
  // URL as soon as the input changes, keeping any replay Blob intact.
  for (const item of [inputImg, maskImg]) {
    watch(item, (after, before) => {
      if (before?.url !== after?.url) releaseUrl(before?.url);
    }, { flush: 'sync' });
  }
  onBeforeUnmount(() => {
    session.value?.stop();
    pending.image = pending.mask = null;
    releaseUrl(inputImg.value?.url);
    releaseUrl(maskImg.value?.url);
  });
  watch(world, (mode, prev) => {
    if (mode || prev) {
      clearInput();
      error.value = '';
      trueCfg.value = '';
    }
  });
  steps.value = '';
  guidance.value = '';
  editKind.value = 'any';
  strength.value = 0.8;
  watch(
    nativeModel,
    (m) => {
      session.value?.stop();
      pending.image = pending.mask = null;
      count.value = 1;
      control.value = controlMask.value = null;
      controlStart.value = controlEnd.value = controlScale.value = '';
      extraControls.value = [];
      options.value = {};
      sdDraft.value = sdDefaults();
      loras.value = [];
      references.value = [];
      size.value = current.value?.capabilities?.includes('text') || type.value || sd.value?.default_size ? 0 : 512;
      error.value = '';
      session.value = m ? new HttpImage(store.api, m) : null;
      modelName.value = m;
      phase.value = m ? 'ready' : 'idle';
    },
    { immediate: true },
  );
}

const busy = computed(() => ['loading', 'preparing', 'generating'].includes(phase.value));
if (props.native) watch(busy, (active) => emit('busy', active));
const canLoad = computed(() => !busy.value && (PRESETS[source.value] || (source.value === 'custom' && custom.value.trim()) || (source.value === 'folder' && folderFiles.value?.length)));
const progressLine = computed(() => {
  const p = progress;
  if (!p.count) return 'Finding the model files…';
  const verb = p.phase === 'download' ? 'Downloading' : 'Reading';
  const amount = p.size ? `${fmt(p.got)} of ${fmt(p.size)}` : fmt(p.got);
  return `${verb} ${p.file} (file ${p.index + 1} of ${p.count}): ${amount}`;
});
const progressFraction = computed(() => (progress.size ? progress.got / progress.size : 0));

function fmt(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)} MB`;
  return `${(n / 1e3).toFixed(0)} kB`;
}

function stepLabel(result) {
  if (result.hires && result.steps > result.hires.denoise) {
    return result.steps + ' steps (' + (result.steps - result.hires.denoise) + ' + ' + result.hires.denoise + ')';
  }
  const unit = { tiles: 'tile', tokens: 'token' }[result.stepUnit] || 'step';
  return result.steps + ' ' + unit + (result.steps === 1 ? '' : 's');
}

// Avoid displaying the trailing digits of an f32 expanded to a JSON number.
const displayNumber = value => Number.isFinite(value) ? Number(value.toPrecision(7)) : value;

const pause = () => new Promise((r) => setTimeout(r, 0));

async function load() {
  error.value = '';
  phase.value = 'loading';
  result.value = null;
  session.value = null;
  engine = null;
  loras.value = [];
  localLoraIds.value = [];
  Object.assign(progress, { file: '', index: 0, count: 0, got: 0, size: 0, phase: '' });
  try {
    if (gpuHost) gpuHost.device.destroy();
    const preset = PRESETS[source.value];
    const settings = wasmImageOptions(params, preset?.ancestral, preset?.sampler);
    // Ask for an adapter directly: the page's own probe may still be running.
    gpuHost = useGpu.value && hasJspi ? await WebGpuHost.create(props.log) : null;
    engine = await Oxinfer.create(WASM_URL, { gpu: gpuHost, log: props.log });
    const onProgress = (p) => Object.assign(progress, p);
    if (source.value === 'folder') {
      modelName.value = folderFiles.value[0]?.webkitRelativePath?.split('/')[0] || 'Local model';
      await loadDiffusersFromFolder(engine, folderFiles.value, onProgress);
    } else {
      const spec = preset ? preset.repo : custom.value;
      modelName.value = preset ? preset.name : spec.split('/').filter(Boolean).pop();
      await loadDiffusersFromUrl(engine, sourceBase(spec), onProgress);
    }
    const presetLoras = preset?.loras || [];
    const files = await loadLoras(engine, [...presetLoras, ...extraLoras.value], onProgress);
    const { fixed, adapters, selected } = splitLoras(files, selectable.value ? presetLoras.length : files.length);
    phase.value = 'preparing';
    await nextTick();
    await pause();
    engine.sdLoad('/model', fixed, { adapters, loraCache: warmBlend.value ? 1 : 0 });
    if (params.get('check') === '1') engine.gpuCheckEnable();
    session.value = new WasmImage(engine);
    const info = engine.sdDefaults();
    const d = settings.sampler === 'lcm' ? { steps: 4, guidance: 1 } : preset || info;
    steps.value = Number(params.get('steps') || d.steps);
    guidance.value = Number(params.get('guidance') ?? d.guidance);
    wasmSd.value = wasmSdInfo(info);
    sdDraft.value = { ...sdDefaults(), ...settings.sd, sampler: settings.sampler };
    const plan = sdPlan(sdDraft.value, wasmSd.value);
    if (plan.error) throw new Error(plan.error);
    promptSyntax.value = settings.promptSyntax;
    if (settings.options && !info.xl) throw new Error('Framing hints require Stable Diffusion XL.');
    xl.value = info.xl;
    options.value = settings.options || {};
    sizes.value = [...new Set([256, 384, 512, 768, 1024, info.size])].sort((a, b) => a - b);
    size.value = info.size;
    editKind.value = info.edit;
    if (settings.imageGuidance != null && info.edit !== 'instruct') throw new Error('Image guidance requires an InstructPix2Pix model.');
    imageGuidance.value = settings.imageGuidance ?? 1.5;
    if (info.edit === 'instruct') {
      maskImg.value = null;
      if (params.get('mask')) throw new Error('InstructPix2Pix takes an image and an instruction. Remove the mask to continue.');
    }
    strength.value = info.turbo ? 0.5 : 0.8;
    if (params.get('image')) inputImg.value = await decodeImage(await (await fetch(params.get('image'))).blob());
    if (params.get('mask')) maskImg.value = await decodeImage(await (await fetch(params.get('mask'))).blob());
    if (params.get('strength')) strength.value = Number(params.get('strength'));
    localLoraIds.value = adapters.map((a) => a.id);
    loras.value = selected;
    phase.value = 'ready';
  } catch (e) {
    error.value = friendly(e);
    props.log(`[error] ${e.message || e}`);
    phase.value = 'idle';
    engine = null;
    session.value = null;
    gpuHost?.device.destroy();
    gpuHost = null;
  }
  emit('storage', await cachedBytes());
}

function friendly(e) {
  const m = String(e?.message || e);
  if (/unreachable|out of memory|allocation/i.test(m)) return 'The model did not fit in this tab’s memory.';
  if (/Failed to fetch|NetworkError/i.test(m)) return 'The download failed. Check the connection and that the URL allows cross-origin requests.';
  return m;
}

// Keep a panorama and its mask on the original pixel grid. Other pipelines resize
// the input. Only the in-browser engine needs a separate copy of the RGB bytes.
async function decodeImage(file, keepSize = false) {
  if (file.file_id) return { ...file, url: file.download_url, ...await imageSize(file.download_url) };
  const bmp = await createImageBitmap(file);
  const retainSize = keepSize || world.value || layered.value || features.value.upscale;
  if (retainSize && Math.max(bmp.width, bmp.height) > 4096) {
    bmp.close();
    throw new Error('Choose an image no larger than 4096 pixels on either side.');
  }
  const k = retainSize ? 1 : Math.min(1, (sd.value ? 4096 : 1024) / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * k));
  const h = Math.max(1, Math.round(bmp.height * k));
  if (props.native && k === 1 && file.type === 'image/png') {
    bmp.close();
    return { width: w, height: h, original: file };
  }
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  if (props.native) {
    const png = await new Promise(resolve => c.toBlob(resolve, 'image/png'));
    if (!png) throw new Error('Could not encode a PNG for this image.');
    return { width: w, height: h, original: new File([png], 'image.png', { type: 'image/png' }) };
  }
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; j < rgb.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return { width: w, height: h, rgb, url: c.toDataURL('image/png') };
}

// Allocate only for accepted decodes. A slow or replaced file should
// never leave an object URL behind.
function preview(image) {
  return image.original ? { ...image, url: URL.createObjectURL(image.original) } : image;
}

async function pick(e, isMask) {
  const f = e.target.files?.[0];
  if (!f) return;
  e.target.value = '';
  return selectImage(f, isMask);
}

// An editor opened from Segment must never mix the new picture with
// an old mask (or the reverse), even if either preview fails to decode.
async function receiveImage(file, mask) {
  if (!mask) return selectImage(file, false);
  const ticket = Symbol();
  pending.image = pending.mask = ticket;
  const current = () => pending.image === ticket && pending.mask === ticket;
  try {
    if (!features.value.mask) throw new Error('Choose an inpainting model.');
    const [image, area] = await Promise.all([decodeImage(file, true), decodeImage(mask, true)]);
    if (!current()) return;
    if (image.width !== area.width || image.height !== area.height) throw new Error('The selection and image dimensions differ.');
    inputImg.value = preview(image);
    maskImg.value = preview(area);
    references.value = [];
    error.value = '';
  } catch (e) {
    if (current()) error.value = 'Could not open the selection. ' + e.message;
  } finally {
    if (pending.image === ticket) pending.image = null;
    if (pending.mask === ticket) pending.mask = null;
  }
}

async function selectImage(f, isMask, keepSize = false) {
  const key = isMask ? 'mask' : 'image';
  const ticket = Symbol();
  pending[key] = ticket;
  const active = session.value;
  const current = () => session.value === active && pending[key] === ticket;
  try {
    const target = isMask ? maskImg : inputImg;
    const img = await decodeImage(f, keepSize);
    if (current()) {
      target.value = preview(img);
      error.value = '';
    }
  } catch (err) {
    if (current()) error.value = `That file could not be read as an image (${err.message || err}).`;
  } finally {
    if (pending[key] === ticket) pending[key] = null;
  }
}

function clearInput() {
  pending.image = pending.mask = null;
  references.value = [];
  inputImg.value = null;
  maskImg.value = null;
}

// Keep the server's original PNG bytes for another edit or a download,
// including transparent pixels that a canvas round trip could change.
async function useInput(url) {
  const entry = result.value;
  const file = resultFile(entry, url);
  if (file && (expired(file) || linkExpired(file))) {
    const active = session.value;
    const ticket = Symbol();
    pending.image = ticket;
    const ok = await renew(entry);
    if (pending.image !== ticket) return;
    pending.image = null;
    if (!ok || active !== session.value || result.value !== entry || busy.value) return;
    url = file.download_url;
  }
  pending.image = pending.mask = null;
  inputImg.value = { ...file, url, width: result.value.width, height: result.value.height };
  maskImg.value = null;
  error.value = '';
}

function reuseSeed() {
  seed.value = result.value.seed;
  randomSeed.value = false;
}

const editing = computed(() => features.value.edit && !!inputImg.value);
const needsImage = computed(() => features.value.requiresImage || !!maskImg.value || (editKind.value !== 'img2img' && editKind.value !== 'any'));
const sdEditing = computed(() => !!(editing.value || needsImage.value || type.value));
const editSizes = computed(() => editing.value && !type.value && sdEditSizes(sd.value, inputImg.value));
watch([inputImg, nativeModel, wasmSd], () => {
  editSize.value = 'auto';
  if (editSizes.value) {
    editWidth.value = editSizes.value.match.width;
    editHeight.value = editSizes.value.match.height;
  }
});
const outputSize = computed(() => {
  if (!editSizes.value || editSize.value === 'auto') return {};
  if (editSize.value === 'match') return editSizes.value.match;
  return { width: editWidth.value, height: editHeight.value };
});
const baseSize = computed(() => {
  if (sdEditing.value) return outputSize.value;
  if (size.value === -1) return { width: customWidth.value, height: customHeight.value };
  const side = size.value || sd.value?.default_size;
  return side ? { width: side, height: side } : {};
});
const sdRequest = computed(() => sdPlan(sdDraft.value, sd.value, {
  editing: sdEditing.value, ...baseSize.value, steps: runSteps.value,
  strength: editing.value && usesStrength.value ? strength.value : null,
}));
const usesStrength = computed(() => editKind.value !== 'instruct' && features.value.strength);
const usesMask = computed(() => editKind.value !== 'instruct' && features.value.mask);
watch([inputImg, usesMask], ([image, allowed]) => {
  if (!image || !allowed) painting.value = false;
});
const usesImageGuidance = computed(() => !props.native && editKind.value === 'instruct' && guidance.value > 1);
const validImageGuidance = computed(() => !usesImageGuidance.value || (Number.isFinite(imageGuidance.value) && imageGuidance.value >= 0));
const ready = computed(() => (!background.value || jobs.value?.ready) && session.value && phase.value === 'ready' && !reading.value && !sdRequest.value.error && validImageGuidance.value && (!needsPrompt.value || promptText.value.trim())
  && (!type.value || control.value) && validLayers.value && validSeed.value && validLoras.value && (!needsImage.value || inputImg.value) && (!inpaint.value || maskImg.value));
// Image-to-image runs the last steps * strength steps of the schedule: at least one.
const runSteps = computed(() =>
  props.native || !(editing.value && usesStrength.value && strength.value < 1) ? steps.value : Math.max(steps.value, Math.ceil(1 / strength.value - 1e-4)),
);

async function generate(previous = null) {
  const active = session.value;
  const source = current.value?.source;
  if (previous) {
    if (!active || busy.value || reading.value || previous !== result.value || previous.model !== nativeModel.value) return;
    if (previous.source && source !== previous.source) {
      error.value = 'The model source changed. Review the settings and submit a new request.';
      return;
    }
    if (previous.replay.expires && previous.replay.expires * 1000 <= Date.now()) {
      error.value = 'An input file expired. Choose the input again before generating.';
      return;
    }
    if (previous.replay.request.loras?.some(l => !features.value.loraIds.includes(l.id))) {
      error.value = 'This model no longer offers all the original LoRAs.';
      return;
    }
  } else if (!ready.value) return;
  if (!previous && masked.value) {
    const { width, height } = inputImg.value;
    if (width !== 2 * height || height < 64 || height > 2048 || height % 16) {
      error.value = 'Use a 2:1 panorama with a height of 64 to 2048 pixels, divisible by 16.';
      return;
    }
    if (maskImg.value.width !== width || maskImg.value.height !== height) {
      error.value = `Choose a mask that matches the ${width} × ${height} panorama.`;
      return;
    }
  }
  error.value = '';
  phase.value = 'generating';
  if (!previous && randomSeed.value) seed.value = String(Math.floor(Math.random() * 2 ** 31));
  const requestedSeed = props.native ? seed.value : Number(seed.value);
  const description = previous ? previous.description : features.value.upscale ? '' : promptText.value;
  Object.assign(step, { i: 0, n: props.native ? 0 : runSteps.value });
  nativeStage.value = null;
  if (!props.native) {
    await nextTick();
    await pause();
  }
  const t0 = performance.now();
  try {
    // Masked edits inherit their input size. A perspective photo needs an explicit
    // panorama size even though the request uses the image edits endpoint.
    const custom = !world.value && !editing.value && size.value === -1;
    const height = world.value && !masked.value ? worldHeight.value : editing.value ? 0 : custom ? customHeight.value : size.value;
    const input = previous?.replay.request ?? {
      prompt: description,
      layers: layered.value ? layerCount.value : null,
      resolution: resolution.value,
      scale: features.value.upscale ? scale.value : null,
      negative: negative.value,
      steps: props.native && steps.value === '' ? null : runSteps.value,
      guidance: props.native && guidance.value === '' ? null : guidance.value,
      seed: features.value.upscale ? null : requestedSeed,
      n: layered.value || features.value.upscale ? 1 : count.value,
      options: { ...options.value, ...sdRequest.value.options },
      loras: loras.value,
      control: type.value ? control.value : null,
      extraControls: type.value === 'controlnet' ? extraControls.value : [],
      controlScale: type.value === 'controlnet' ? controlScale.value : null,
      controlStart: type.value === 'controlnet' ? controlStart.value : null,
      controlEnd: type.value === 'controlnet' ? controlEnd.value : null,
      controlMask: type.value === 'controlnet' ? controlMask.value : null,
      references: extraSources.value ? references.value : [],
      width: world.value ? 2 * height : custom ? customWidth.value : outputSize.value.width ?? height,
      height: outputSize.value.height ?? height,
      trueCfg: world.value ? trueCfg.value : null,
      image: editing.value ? inputImg.value : null,
      mask: usesMask.value ? maskImg.value : null,
      strength: world.value ? 1 : usesStrength.value && !references.value.length ? strength.value : null,
      ...(!props.native && {
        sampler: sdDraft.value.sampler,
        promptSyntax: promptSyntax.value,
        imageGuidance: usesImageGuidance.value ? imageGuidance.value : undefined,
      }),
    };
    const replay = props.native ? previous?.replay || imageReplay(input) : null;
    if (props.native && background.value) {
      await jobs.value.submit(active, replay, source, !!previous);
      if (session.value === active) {
        phase.value = 'ready';
        stage.value.scrollTop = 0;
      }
      return;
    }
    const img = await active.generate(
      replay?.request || input,
      (i, n) => {
        nativeStage.value = null;
        Object.assign(step, { i, n });
      },
      (v) => (nativeStage.value = v),
    );
    const secs = (performance.now() - t0) / 1e3;
    if (session.value !== active) return;
    if (props.native) {
      recent.value = addImageResult(recent.value, { ...img, id: ++serial, model: nativeModel.value, source, secs, description, replay });
      showResult(recent.value[0]);
    } else {
      draw(img);
      result.value = { width: img.width, height: img.height, secs, seed: requestedSeed, description, loras: img.loras, sizes: img.sizes,
        sampler: input.sampler, clipSkip: img.clipSkip, hires: img.hires,
        steps: step.n || undefined, guidance: input.guidance, strength: input.image ? input.strength : undefined };
    }
    props.log(`[image ${img.width}x${img.height} in ${secs.toFixed(1)}s]`);
  } catch (e) {
    if (session.value !== active) return;
    if (e.name === 'AbortError') {
      phase.value = 'ready';
      return;
    }
    error.value = friendly(e);
    props.log(`[error] ${e.message || e}`);
  }
  phase.value = 'ready';
}

function draw(img) {
  const c = canvas.value;
  if (!c) return;
  c.width = img.width;
  c.height = img.height;
  const rgba = new Uint8ClampedArray(img.width * img.height * 4);
  for (let i = 0, j = 0; i < img.rgb.length; i += 3, j += 4) {
    rgba[j] = img.rgb[i];
    rgba[j + 1] = img.rgb[i + 1];
    rgba[j + 2] = img.rgb[i + 2];
    rgba[j + 3] = 255;
  }
  c.getContext('2d').putImageData(new ImageData(rgba, img.width, img.height), 0, 0);
}

function save() {
  canvas.value?.toBlob((b) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(b);
    a.download = `oxinfer-${result.value?.seed ?? 'image'}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }, 'image/png');
}

function onKey(e) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    generate();
  }
}

onMounted(async () => {
  if (props.auto) {
    await load();
    if (engine) {
      for (let i = 0; i < Number(params.get('repeat') || 1); i++) await generate();
      if (params.get('dump') === '1' && result.value) props.log(`[png ${canvas.value.toDataURL('image/png')}]`);
      props.log(`[image-done ${result.value ? `${result.value.width}x${result.value.height} ${result.value.secs.toFixed(2)}s` : 'none'}]`);
      if (params.get('check') === '1') props.log(`[gpu check: ${engine.gpuCheckSummary()}]`);
    }
    fetch('/exit', { method: 'POST' }).catch(() => {});
  }
});
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="native ? nativeModel : modelName" :required="!native || !nativeModel" label="Model and image options">
      <ModelPicker v-if="native" v-model="nativeModel" kind="image" title="Image model" @manage="emit('manage')" />
      <section v-else aria-labelledby="img-model-h">
        <h2 id="img-model-h">Image model</h2>
        <fieldset class="choices" :disabled="busy">
          <legend class="sr-only">Where the model comes from</legend>
          <label class="choice">
            <input v-model="source" type="radio" value="sd15" />
            <span>
              <strong>SD 1.5</strong>
              <small>2.1 GB from Hugging Face, with the LCM-LoRA so a 512×512 image takes 4 steps. The lighter model.</small>
            </span>
          </label>
          <label class="choice">
            <input v-model="source" type="radio" value="turbo" />
            <span>
              <strong>SD-Turbo</strong>
              <small>2.6 GB from Hugging Face. Makes a 512×512 image in one step.</small>
            </span>
          </label>
          <label class="choice">
            <input v-model="source" type="radio" value="pix2pix" />
            <span>
              <strong>InstructPix2Pix</strong>
              <small>2.1 GB from Hugging Face. Edits a picture you give it by instruction (“make it snowy”), in 4 steps with the LCM-LoRA.</small>
            </span>
          </label>
          <label class="choice">
            <input v-model="source" type="radio" value="custom" />
            <span>
              <strong>Another Stable Diffusion model</strong>
              <small>A diffusers repo id or folder URL (SD 1.x or 2.x, inpainting models too).</small>
            </span>
          </label>
          <input v-if="source === 'custom'" v-model="custom" class="field" type="text" placeholder="org/name, https://… or ./folder" aria-label="Diffusers repo id or folder URL" spellcheck="false" />
          <label class="choice">
            <input v-model="source" type="radio" value="folder" />
            <span>
              <strong>A folder on this computer</strong>
              <small>A diffusers pipeline folder with model_index.json.</small>
            </span>
          </label>
          <input v-if="source === 'folder'" class="field" type="file" webkitdirectory directory multiple aria-label="Model folder" @change="(e) => (folderFiles = e.target.files)" />
          <details :open="source === 'custom' || source === 'folder'">
            <summary>Additional LoRAs ({{ extraLoras.length || 'optional' }})</summary>
            <label class="block">LoRA files on this computer
              <input class="field" type="file" accept=".safetensors" multiple @change="(e) => (loraFiles = Array.from(e.target.files))" />
            </label>
            <label class="block">LoRA URLs or Hugging Face files
              <input v-model="loraSources" class="field" type="text" placeholder="org/name/file.safetensors:0.8" aria-label="LoRA files, comma separated, each with an optional :scale" spellcheck="false" />
            </label>
            <p class="hint">Separate files with commas. Add :scale to set a strength. Changes apply the next time you load the model.</p>
            <label class="inline"><input v-model="selectable" type="checkbox" /> Choose LoRAs per image</label>
            <p class="hint">By default, all adapters merge once at load. Choosing per image uses extra memory and lets you change up to eight adapters without reloading.</p>
            <label v-if="selectable" class="inline"><input v-model="warmBlend" type="checkbox" /> Cache the last blend for faster reuse (uses more memory)</label>
            <p v-if="selectable && extraLoras.length > 8" class="hint">The first eight start selected. You can swap them after loading.</p>
            <p v-if="PRESETS[source]?.loras.length" class="hint">The preset’s LCM-LoRA stays active.</p>
          </details>
        </fieldset>
        <label v-if="device.gpu && hasJspi" class="inline row"><input v-model="useGpu" type="checkbox" /> Use the GPU</label>
        <p v-else class="hint">Without WebGPU every step runs on one CPU thread: expect minutes per image.</p>
        <button class="primary" type="button" :disabled="!canLoad" @click="load">{{ phase === 'idle' ? 'Load model' : 'Load again' }}</button>
        <div v-if="phase === 'loading'" class="progress" role="status">
          <div class="bar"><div class="fill" :style="{ width: `${(progressFraction * 100).toFixed(1)}%` }"></div></div>
          <p>{{ progressLine }}</p>
        </div>
        <p v-else-if="phase === 'preparing'" class="status" role="status">Converting the weights. The page may not respond for a while.</p>
        <p v-else-if="phase === 'ready' || phase === 'generating'" class="status ready" role="status">{{ modelName }} is ready.</p>
        <p v-if="error" class="error" role="alert">{{ error }}</p>
      </section>

      <p v-if="native && error" class="error" role="alert">{{ error }}</p>
      <section v-if="features.loraIds.length || loras.length" aria-labelledby="loras-h">
        <h2 id="loras-h">LoRA adapters</h2>
        <select class="field" aria-label="Add LoRA" :disabled="busy || loras.length >= 8 || !availableLoras.length" @change="addLora">
          <option value="">{{ loras.length >= 8 ? 'Limit of 8 adapters reached' : availableLoras.length ? 'Add LoRA…' : 'All adapters added' }}</option>
          <option v-for="id in availableLoras" :key="id" :value="id">{{ id }}</option>
        </select>
        <p class="hint">Use adapters in the order shown. Choose a scale from −4 to 4. The default is 1.</p>
        <div v-for="(lora, i) in loras" :key="lora.id">
          <div class="inline">
            <label class="inline lora">
              <span>{{ lora.id }}<span class="sr-only"> scale</span></span>
              <input v-model.number="lora.scale" class="num" type="number" min="-4" max="4" step="any" :disabled="busy" :aria-invalid="!validScale(lora.scale)" />
            </label>
            <button type="button" class="link" :aria-label="`Remove ${lora.id}`" :disabled="busy" @click="loras.splice(i, 1)">Remove</button>
          </div>
          <p v-if="!features.loraIds.includes(lora.id)" class="error" role="alert">This adapter is unavailable. Remove it to continue.</p>
          <p v-else-if="!validScale(lora.scale)" class="error" role="alert">Enter a scale from −4 to 4.</p>
        </div>
        <button v-if="loras.length > 1" type="button" class="link" :disabled="busy" @click="loras = []">Clear LoRAs</button>
      </section>
      <section v-if="type" aria-labelledby="control-h">
        <h2 id="control-h">{{ type === 'controlnet' ? 'ControlNet' : 'Flux control' }}</h2>
        <MediaInput target="control" label="Control image" accept="image" v-model="control" />
        <template v-if="type === 'controlnet'">
          <MediaInput label="Additional control images" accept="image" multiple v-model="extraControls" />
          <label v-if="extraControls.length" class="block">Control scales<input type="text" class="field" v-model.trim="controlScale" placeholder="One number or a comma list" /></label>
          <label v-else class="inline">Control scale <input type="number" step="0.1" min="0" class="num" v-model="controlScale" placeholder="default" /></label>
          <label class="inline">Control start <input type="number" step="0.05" min="0" max="1" class="num" v-model="controlStart" placeholder="0" /></label>
          <label class="inline">Control end <input type="number" step="0.05" min="0" max="1" class="num" v-model="controlEnd" placeholder="1" /></label>
          <MediaInput label="Control mask (optional)" accept="image" v-model="controlMask" />
        </template>
      </section>
      <section v-if="world === 'text'" aria-labelledby="img-world-h">
        <h2 id="img-world-h">360° panorama</h2>
        <p class="hint">Describe the whole scene, including what should be behind you.</p>
      </section>
      <p v-else-if="native && !features.edit && !type" class="hint">This model creates images from text only. Choose a model with image editing to start from a picture.</p>
      <section v-else-if="features.edit && (phase === 'ready' || phase === 'generating')" aria-labelledby="img-edit-h">
        <h2 id="img-edit-h">{{ world ? '360° panorama' : layered ? 'Separate layers' : features.upscale ? 'Upscale an image' : needsImage ? 'Image to edit' : 'Start from an image' }}</h2>
        <p v-if="world === 'image'" class="hint">Choose a perspective photo to extend into a panorama, or a 2:1 panorama and a matching mask. White areas are repainted.</p>
        <p v-else-if="world" class="hint">Choose a 2:1 panorama and a matching mask. Paint the parts of the {{ world }} to complete in white.</p>
        <p v-else-if="layered" class="hint">Choose one image to separate into transparent PNG layers. Leave the caption blank to let the model describe it.</p>
        <p v-else-if="features.upscale" class="hint">Choose one image. The model processes it in tiles without a text prompt.</p>
        <p v-else-if="inpaint" class="hint">Choose a picture and a mask. White areas are repainted from the description.</p>
        <p v-else-if="needsImage" class="hint">Choose a picture, then say what to change.</p>
        <p v-else class="hint">Optional. Choose a picture and describe the changes. <template v-if="usesMask">With a mask, only white areas are repainted.</template></p>
        <label class="block">Image
          <input class="field" type="file" accept="image/*" :disabled="busy" @change="pick($event, false)" />
        </label>
        <FileSource v-if="native && !busy" accept="image" target="image" label="Reuse input image" @pick="receiveImage" />
        <MediaInput v-if="extraSources && inputImg" label="Additional images (multi-image models)" accept="image" multiple v-model="references" />
        <img v-if="inputImg" class="thumb" :src="inputImg.url" :alt="`Input image, ${inputImg.width}×${inputImg.height}`" />
        <template v-if="usesMask">
          <label class="block">Mask ({{ inpaint ? 'required' : 'optional' }})
            <input class="field" type="file" accept="image/*" :disabled="busy" @change="pick($event, true)" />
          </label>
          <FileSource v-if="native && !busy" accept="image" label="Reuse mask" @pick="selectImage($event, true)" />
          <img v-if="maskImg" class="thumb" :src="maskImg.url" alt="Mask" />
          <div v-if="inputImg || maskImg" class="row-actions wrap">
            <button v-if="inputImg && Math.max(inputImg.width, inputImg.height) <= 4096" type="button" class="quiet" :disabled="busy || reading"
              @click="painting = true">{{ maskImg ? 'Refine mask' : 'Draw mask' }}</button>
            <button v-if="maskImg" type="button" class="link" :disabled="busy || reading" @click="maskImg = null">Remove mask</button>
          </div>
        </template>
        <template v-if="usesStrength && !world && !references.length && (!sd || editing)">
          <label class="inline">Strength <input v-model.number="strength" class="num" type="number" min="0.05" max="1" step="0.05" /></label>
          <p class="hint">Lower strength keeps more of the picture. A strength of 1 starts from noise.</p>
          <p v-if="sd && runSteps && !sdRequest.error" class="hint">Edit · {{ denoiseSteps(runSteps, strength) }} of {{ runSteps }} steps</p>
        </template>
        <template v-else-if="!native && editKind === 'instruct'">
          <label class="inline">Image guidance
            <input v-model.number="imageGuidance" class="num" type="number" min="0" step="any" :disabled="!usesImageGuidance || busy" :aria-invalid="!validImageGuidance" />
          </label>
          <p v-if="!validImageGuidance" class="error" role="alert">Enter a nonnegative number for image guidance.</p>
          <p class="hint">Set Guidance above 1 to control how closely the edit follows the picture. Image guidance below 1 disables both guidance scales.</p>
        </template>
        <p v-if="reading" class="hint" role="status">Reading image…</p>
        <button v-if="inputImg || maskImg || reading" class="link" type="button" :disabled="busy" @click="clearInput">Clear the image</button>
      </section>

      <section v-if="features.upscale" aria-labelledby="upscale-h">
        <h2 id="upscale-h">Settings</h2>
        <label class="inline">Scale
          <select v-model="scale"><option v-for="n in [1, 2, 4]" :key="n" :value="n">{{ n }}×</option></select>
        </label>
        <ImageOptions :key="nativeModel" v-model="options" upscale />
      </section>
      <section v-else-if="phase === 'ready' || phase === 'generating'" aria-labelledby="img-set-h">
        <h2 id="img-set-h">Settings</h2>
        <template v-if="layered">
          <label class="inline">Layers <input v-model.number="layerCount" class="num" type="number" min="1" max="8" /></label>
          <p v-if="!validLayers" class="error" role="alert">Choose a whole number from 1 to 8.</p>
          <label class="inline">Working resolution
            <select v-model="resolution"><option :value="640">640</option><option :value="1024">1024</option></select>
          </label>
        </template>
        <label v-if="native && !layered" class="inline">Image count <input v-model="count" class="num" type="number" min="1" max="10" /></label>
        <label class="inline">Steps <input v-model.number="steps" class="num" type="number" min="1" :max="layered ? 200 : 100" :placeholder="native ? 'default' : ''" /></label>
        <label class="inline">Guidance <input v-model.number="guidance" class="num" type="number" min="0" :max="world ? 50 : 20" step="0.5" :placeholder="native ? 'default' : ''" /></label>
        <label v-if="world" class="inline">True CFG scale <input v-model.number="trueCfg" class="num" type="number" min="0" step="0.5" placeholder="default" /></label>
        <p v-if="native" class="hint">Leave fields blank for the model’s defaults.</p>
        <template v-if="!native">
          <label class="inline">Prompt syntax
            <select v-model="promptSyntax" :disabled="busy">
              <option value="plain">Plain</option>
              <option value="compel">Compel</option>
              <option value="compel-truncate">Compel (truncate)</option>
            </select>
          </label>
          <p v-if="promptSyntax !== 'plain'" class="hint">Weight either prompt with fox++ or (green pines)1.3.
            {{ promptSyntax === 'compel' ? 'Long prompts use several chunks.' : 'Long prompts are cut to one chunk.' }}
          </p>
          <SdxlSizeHints v-if="xl" v-model="options" />
        </template>
        <label v-if="world && !masked" class="inline">Panorama size
          <select v-model.number="worldHeight">
            <option v-for="h in [256, 512, 768, 960, 1024, 2048]" :key="h" :value="h">{{ 2 * h }} × {{ h }}</option>
          </select>
        </label>
        <p v-else-if="masked && inputImg" class="hint">Output size matches the {{ inputImg.width }} × {{ inputImg.height }} input.</p>
        <template v-else-if="editSizes">
          <label class="block">Edit size
            <select class="field" v-model="editSize">
              <option value="auto">Automatic{{ editSizes.auto ? ' · ' + editSizes.auto.width + ' × ' + editSizes.auto.height : '' }}</option>
              <option value="match">{{ editSizes.exact ? 'Match input' : 'Nearest to input' }} · {{ editSizes.match.width }} × {{ editSizes.match.height }}</option>
              <option value="custom">Custom</option>
            </select>
          </label>
          <template v-if="editSize === 'custom'">
            <label class="inline">Edit width <input v-model="editWidth" type="number" min="64" max="4096" class="num" /></label>
            <label class="inline">Edit height <input v-model="editHeight" type="number" min="64" max="4096" class="num" /></label>
          </template>
          <p class="hint">Input {{ inputImg.width }} × {{ inputImg.height }}. The model fits and center crops both the image and mask. Use multiples of {{ sd.size_multiple }} pixels.</p>
        </template>
        <label v-else-if="!world && !editing && !needsImage" class="inline">Size
          <select v-model.number="size">
            <option v-if="native" :value="0">Model default</option>
            <option :value="-1">Custom</option>
            <option v-for="side in sizes" :key="side" :value="side">{{ side }} × {{ side }}</option>
          </select>
        </label>
        <template v-if="!world && !editing && !needsImage && size === -1">
          <label class="inline">Width <input v-model="customWidth" type="number" min="64" max="4096" class="num" /></label>
          <label class="inline">Height <input v-model="customHeight" type="number" min="64" max="4096" class="num" /></label>
        </template>
        <StableDiffusionSettings v-if="sd" v-model="sdDraft" :sd="sd" :native="native" :editing="sdEditing"
          :disabled="busy" :plan="sdRequest" :width="baseSize.width || undefined" :height="baseSize.height || undefined" />
        <label class="inline">Seed
          <input v-if="native" v-model.trim="seed" class="field seed" type="text" inputmode="numeric" :disabled="randomSeed" />
          <input v-else v-model.number="seed" class="num" type="number" min="0" :disabled="randomSeed" />
        </label>
        <p v-if="!validSeed" class="error" role="alert">Enter a whole number from 0 to 18446744073709551615.</p>
        <label class="inline"><input v-model="randomSeed" type="checkbox" /> New seed each time</label>
        <label class="block">Leave out
          <input v-model="negative" class="field" type="text" placeholder="blurry, text" aria-label="Negative prompt" />
        </label>
        <p class="hint">Leaving things out needs {{ world ? 'a true CFG scale' : 'guidance' }} above 1.</p>
        <ImageOptions v-if="native && !world && !layered" :xl="features.xl" :sd="!!sd" :editing="editing" :key="nativeModel" v-model="options" />
      </section>
    </SettingsPanel>
    <PaintMask v-if="painting && inputImg && usesMask" :image="inputImg" :mask="maskImg"
      @apply="selectImage($event, true, true)" @close="painting = false" />

    <section class="canvas-pane" aria-label="Image">
      <div ref="stage" class="stage">
        <ImageJobs v-if="native && jobsOpened" ref="jobs" :enabled="background" :model="nativeModel" :busy="busy || reading"
          :shown="result?.jobId" @result="showJob" @busy="emit('jobs', $event)" />
        <div v-if="native && (recent.length > 1 || compareOptions.length)" class="history">
          <label v-if="recent.length > 1">Recent results
            <select class="field" aria-label="Recent results" :disabled="busy" :value="result.id"
              @change="showResult(recent.find(item => item.id === Number($event.target.value)))">
              <option v-for="item in recent" :key="item.id" :value="item.id">
                #{{ item.id }} · {{ item.model }} · {{ item.description.trim().slice(0, 48) || item.width + ' × ' + item.height }}
              </option>
            </select>
          </label>
          <label v-if="compareOptions.length">Compare with
            <select class="field" aria-label="Compare with" :value="comparing?.id || ''" :disabled="busy" @change="compareWith">
              <option value="">Off</option>
              <option v-for="item in compareOptions" :key="item.id" :value="item.id">
                #{{ item.id }} · {{ item.model }}<template v-if="item.seed != null"> · Seed {{ item.seed }}</template>
              </option>
            </select>
          </label>
          <button v-if="recent.length > 1" type="button" class="link" :disabled="busy" @click="comparisonId = ''; recent = [result]">Keep only this result</button>
        </div>
        <p v-if="result?.missing" role="status" class="hint warn-text">{{ result.missing }} temporary {{ result.missing === 1 ? 'file is' : 'files are' }} no longer available. Remaining files keep their original numbers.</p>
        <p v-if="resultError" role="alert" class="error">{{ resultError }}</p>
        <canvas v-if="!native" v-show="result" ref="canvas" class="picture" :aria-label="result ? `Generated image: ${result.description}` : ''"></canvas>
        <template v-else-if="result?.url">
          <div class="comparison" :style="{ maxWidth: Math.min(768, result.width) + 'px' }">
            <img :src="result.url" class="picture" @error="imageUnavailable" :alt="result.description || 'Generated image'" />
            <template v-if="comparing">
              <img :src="comparing.url" class="reference checker" @error="imageUnavailable" :alt="comparing.description || 'Comparison image'"
                :style="{ clipPath: 'inset(0 ' + (100 - split) + '% 0 0)' }" />
              <span class="divider" :style="{ left: split + '%' }"></span>
            </template>
          </div>
          <div v-if="comparing" class="wipe">
            <span>#{{ comparing.id }}</span>
            <input v-model.number="split" type="range" min="0" max="100" aria-label="Image comparison"
              :aria-valuetext="`${split}% of result ${comparing.id}, ${100 - split}% of result ${selectedLabel}`" />
            <span>#{{ selectedLabel }}</span>
          </div>
        </template>
        <ImageLayers v-else-if="result?.layers" :key="result.id" :entry="result" v-model:layout="result.layout"
          :renew="renew" :check-download="checkDownload" @unavailable="imageUnavailable" :disabled="busy || reading" :editable="features.edit" @use="useInput" />
        <p v-if="!result && !background && phase !== 'generating'" class="empty">
          <template v-if="phase !== 'ready'">{{ native ? 'Set up an image model, then describe a picture.' : 'Load an image model, then describe a picture.' }}</template>
          <template v-else-if="layered">Choose a picture, then press Separate layers.</template>
          <template v-else-if="features.upscale">Choose a picture, then press Upscale.</template>
          <template v-else-if="inpaint">Choose a picture and a mask, then describe the changes.</template>
          <template v-else-if="needsImage">Choose an image, then say what to change.</template>
          <template v-else>Describe an image, then press Generate.</template>
        </p>
        <p v-if="phase === 'generating'" class="working" role="status">
          {{ native ? nativeLine : step.i < step.n ? `Denoising, step ${step.i + 1} of ${step.n}…` : 'Decoding the image…' }}
        </p>
        <div v-if="result?.batch" class="batch" role="group" aria-label="Image batch">
          <button v-for="(item, i) in result.batch" :key="i" type="button" class="quiet" :disabled="busy || reading"
            :aria-pressed="i === (result.batchIndex ?? 0)" :title="item.seed == null ? '' : 'Seed ' + item.seed" @click="selectBatch(i)">
            <img :src="item.url" class="checker" loading="lazy" @error="imageUnavailable" alt="" />
            Image {{ numberInBatch(result, i) }}
          </button>
        </div>
        <div v-if="result && phase !== 'generating'" class="meta">
          <span>{{ result.width }} × {{ result.height }}</span>
          <span v-if="result.node || result.nodeId" :title="result.nodeId">On {{ result.node || result.nodeId }}</span>
          <span v-if="result.steps != null">{{ stepLabel(result) }}<template v-if="!result.hires && result.requestedSteps != null && result.requestedSteps !== result.steps"> ({{ result.requestedSteps }} requested)</template></span>
          <span v-if="result.sampler" :title="result.sampler">Sampler {{ samplerLabel(result.sampler) }}</span>
          <span v-if="result.clipSkip != null">CLIP skip {{ result.clipSkip }}</span>
          <template v-if="result.hires">
            <span>Hires fix · {{ result.hires.baseWidth }} × {{ result.hires.baseHeight }} at {{ result.hires.scale }}×</span>
            <span>Second pass · {{ result.hires.denoise }} of {{ result.hires.steps }} steps · strength {{ displayNumber(result.hires.strength) }}</span>
          </template>
          <span v-if="result.promptSyntax && result.promptSyntax !== 'plain'">{{ result.promptSyntax }}</span>
          <span v-if="result.guidance != null">Guidance {{ displayNumber(result.guidance) }}</span>
          <span v-if="result.imageGuidance != null">Image guidance {{ displayNumber(result.imageGuidance) }}</span>
          <span v-if="result.strength != null">Strength {{ displayNumber(result.strength) }}</span>
          <template v-if="result.sizes">
            <template v-for="[key, label, order] in sizeFields" :key="key">
              <span v-if="result.sizes[key]" :title="order">{{ label }} {{ result.sizes[key].join(', ') }}</span>
              <span v-if="result.sizes['negative_' + key] && String(result.sizes['negative_' + key]) !== String(result.sizes[key])" :title="order">Negative {{ label.toLowerCase() }} {{ result.sizes['negative_' + key].join(', ') }}</span>
            </template>
          </template>
          <span v-if="result.generation != null">{{ result.generation.toFixed(2) }} s generating</span>
          <span v-if="result.elapsed != null">{{ result.elapsed.toFixed(2) }} s on server</span>
          <span v-else-if="result.secs != null">{{ result.secs.toFixed(1) }} s</span>
          <span v-if="result.seed != null">{{ result.batchSeed && result.batch ? 'Batch seed' : 'Seed' }} {{ result.seed }}</span>
          <span v-for="lora in result.loras" :key="lora.id">LoRA {{ lora.id }} × {{ lora.scale }}</span>
          <button v-if="native && result.loras?.length && result.loras.every(l => features.loraIds.includes(l.id))"
            type="button" class="link" :disabled="busy" @click="loras = result.loras.map(({ id, scale }) => ({ id, scale }))">Reuse LoRAs</button>
          <button v-if="native && result.seed != null && !features.upscale" type="button" class="link" @click="reuseSeed">Reuse seed</button>
          <button v-if="!native" class="link" type="button" @click="save">Save as PNG</button>
          <template v-else>
            <span v-if="result.model && result.model !== nativeModel" class="hint">Made with {{ result.model }}</span>
            <button v-if="result.replay && result.model === nativeModel" type="button" class="quiet"
              :disabled="busy || reading" title="Submit the original inputs, settings and seed. Your draft stays unchanged."
              @click="generate(result)">{{ result.batch ? 'Run batch again' : 'Run again' }}</button>
            <button type="button" class="link" :disabled="busy" @click="dismissResult">Dismiss result</button>
            <a v-if="result.url" class="link" :href="result.url" @click="checkDownload($event, result.url)" :download="`oxinfer-${result.seed ?? 'image'}.png`">Save as PNG</a>
            <OpenWith v-if="result.url" :file="resultFile(result, result.url)" :png="result.url" name="oxinfer.png" from="image" :disabled="busy" />
            <button v-if="result.url && features.edit" class="link" type="button" :disabled="busy" @click="useInput(result.url)">Use as input</button>
          </template>
        </div>
        <details v-if="native && result?.description && !busy" class="more result-prompt">
          <summary>Original prompt</summary>
          <p>{{ result.description }}</p>
          <p v-if="result.replay?.request.negative"><strong>Leave out</strong> · {{ result.replay.request.negative }}</p>
          <div class="actions">
            <CopyText label="Copy original prompt" :text="result.description" />
            <button v-if="!features.upscale" type="button" class="link" @click="promptText = result.description">Reuse prompt</button>
          </div>
        </details>
      </div>
      <form class="composer" @submit.prevent="generate()">
        <textarea
          v-if="!features.upscale"
          v-model="promptText"
          rows="2"
          :placeholder="phase === 'idle' ? 'Load a model first' : layered ? 'Optional caption' : !needsPrompt ? 'Optional description of the panorama' : editKind === 'instruct' ? 'Say what to change, e.g. make it winter' : 'Describe the image'"
          :aria-label="layered ? 'Optional caption' : editKind === 'instruct' ? 'Edit instruction' : 'Image description'"
          :disabled="!session"
          @keydown="onKey"
        ></textarea>
        <div class="actions">
          <button type="submit" class="primary" :disabled="!ready">{{ layered ? 'Separate layers' : features.upscale ? 'Upscale' : editing || needsImage ? 'Edit' : 'Generate' }}</button>
          <label v-if="native && store.api.files.enabled" class="inline" title="Let the server finish after you leave, or retrieve an existing job by ID">
            <input type="checkbox" v-model="background" :disabled="busy" /> Run in background
          </label>
          <button v-if="native && phase === 'generating'" class="link" type="button" @click="session.stop()">Cancel</button>
        </div>
      </form>
    </section>
  </main>
</template>

<style scoped>
h2 {
  margin: 0 0 0.6rem;
  font-family: var(--display);
  font-size: 1.15rem;
  font-weight: 650;
}
.choices {
  border: 0;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 0.5rem;
}
.choice {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 0.6rem;
  cursor: pointer;
}
.choice input {
  margin-top: 0.35rem;
  accent-color: var(--verdigris);
}
.choice small {
  display: block;
  color: var(--muted);
  font-size: 0.85rem;
  line-height: 1.4;
}
.field {
  width: 100%;
  padding: 0.45rem 0.6rem;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: var(--surface);
}
.row {
  margin-top: 1rem;
}
.inline {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  margin: 0.35rem 0;
}
.lora {
  flex: 1;
  justify-content: space-between;
  overflow-wrap: anywhere;
}
.lora .num {
  flex: none;
  width: 5rem;
}
.block {
  display: grid;
  gap: 0.3rem;
  margin: 0.6rem 0 0;
}
.inline select,
.num {
  padding: 0.25rem 0.4rem;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: var(--surface);
}
.num {
  width: 6rem;
}
.hint {
  margin: 0.4rem 0 0;
  color: var(--muted);
  font-size: 0.85rem;
}
button {
  cursor: pointer;
}
button:disabled {
  cursor: default;
  opacity: 0.45;
}
.primary {
  margin-top: 1rem;
  padding: 0.55rem 1.2rem;
  border: 0;
  border-radius: 4px;
  background: var(--verdigris-deep);
  color: var(--paper);
  font-weight: 650;
}
.link {
  padding: 0;
  border: 0;
  background: none;
  color: var(--verdigris-deep);
  text-decoration: underline;
  text-underline-offset: 0.15em;
}
.progress p,
.status,
.error {
  margin: 0.6rem 0 0;
  font-size: 0.9rem;
}
.bar {
  height: 6px;
  margin-top: 1rem;
  background: var(--line);
  border-radius: 3px;
  overflow: hidden;
}
.fill {
  height: 100%;
  background: var(--verdigris);
  transition: width 0.2s linear;
}
.ready {
  color: var(--verdigris-deep);
}
.error {
  color: var(--error);
}
.canvas-pane {
  min-width: 0;
  display: grid;
  grid-template-rows: 1fr auto;
  min-height: 0;
}
.stage {
  overflow: auto;
  overflow-wrap: anywhere;
  padding: 1.5rem clamp(1rem, 4vw, 3rem);
}
.batch { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .75rem; }
.batch button { display: grid; gap: .25rem; justify-items: center; font-size: .86rem; padding: .3rem; margin: 0; }
.batch button[aria-pressed=true] { outline: 2px solid var(--verdigris); }
.batch img { object-fit: contain; width: 4.75rem; height: 3.5rem; }
.history, .wipe { display: flex; gap: .6rem; font-size: .88rem; align-items: baseline; }
.history { margin-bottom: 1rem; flex-wrap: wrap; align-items: end; }
.history label { min-width: 0; flex: 1 1 12rem; max-width: 23rem; }
.history select { margin-top: .25rem; text-overflow: ellipsis; }
.comparison { position: relative; }
.comparison .picture { width: 100%; }
.reference { position: absolute; inset: 0; width: 100%; height: 100%; }
.divider { position: absolute; top: 0; bottom: 0; border-left: 2px solid white; box-shadow: 0 0 3px #0009; }
.wipe { max-width: 768px; align-items: center; margin: .75rem 0; }
.wipe input { flex: 1; min-width: 0; accent-color: var(--verdigris); }
.result-prompt p { white-space: pre-wrap; }
.thumb {
  display: block;
  max-width: 100%;
  max-height: 10rem;
  margin: 0.5rem 0;
  border-radius: 4px;
  box-shadow: 0 0 0 1px var(--line);
}
.picture {
  display: block;
  max-width: min(100%, 768px);
  height: auto;
  border-radius: 4px;
  box-shadow: 0 0 0 1px var(--line);
}
.empty {
  margin: 3rem 0 0;
  color: var(--muted);
  font-family: var(--display);
  font-size: 1.4rem;
}
.working {
  margin: 1rem 0 0;
  color: var(--copper);
  font-family: var(--display);
  font-size: 1.2rem;
}
.seed { min-width: 0; max-width: min(15rem, calc(100% - 3.5rem)); }
.checker { background: repeating-conic-gradient(#9995 0 25%, #aaa1 0 50%) 0 / 16px 16px; }
.meta, .actions { display: flex; align-items: baseline; gap: 0.5rem 1rem; flex-wrap: wrap; }
.meta {
  margin: 0.75rem 0 0;
  color: var(--muted);
  font-size: 0.9rem;
}
.composer {
  padding: 0.75rem clamp(1rem, 4vw, 3rem) 1rem;
  border-top: 1px solid var(--line);
  background: var(--surface);
}
.composer textarea {
  display: block;
  width: 100%;
  max-width: 68ch;
  min-height: 3.2rem;
  resize: vertical;
  padding: 0.6rem 0.75rem;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: var(--paper);
}
.actions .primary {
  margin-top: 0.6rem;
}
.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
}
@media (max-width: 760px) {
  .canvas-pane {
    min-height: 70dvh;
  }
}
</style>
