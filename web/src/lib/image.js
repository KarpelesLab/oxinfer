// Image generation sessions behind one interface (see ImageStudio.vue): the Stable Diffusion
// pipeline of the wasm engine in this tab, or an image model of the native backend.
//
//   session.defaults() -> { size, steps, guidance, turbo, edit, native }
//   session.generate({ prompt, negative, steps, guidance, seed, width, height, ancestral, sampler, promptSyntax,
//                      image, mask, strength, imageGuidance, layers, resolution, loras }, onStep(i, n))
//     -> { width, height, rgb } or { width, height, url, layers?, ...metadata }
// image / mask: { width, height, rgb, url } as ImageStudio decodes them (url: a PNG data URL).

import { appendMedia, linkExpired } from './files.js';
import { readSse } from './api.js';
import { canonicalSampler, denoiseSteps, hiresDefaults, sdDetails, sdQuery, sdSamplers } from './stableDiffusion.js';

export const sizeFields = [
  ['original_size', 'Original size', 'height, width'],
  ['crops_coords_top_left', 'Crop', 'top, left'],
  ['target_size', 'Target size', 'height, width'],
];
const sizeKeys = sizeFields.flatMap(([key]) => [key, 'negative_' + key]);

// Keep diffusers' height-first order, even when the output size is given as WxH.
function sizeHints(values = {}) {
  const hints = {};
  for (const key of sizeKeys) {
    const v = values[key];
    if (v == null || v === '') continue;
    const pair = typeof v === 'string' ? v.split(',').map((s) => /^\d+$/.test(s.trim()) ? Number(s) : NaN) : v;
    const crop = key.endsWith('top_left');
    if (!Array.isArray(pair) || pair.length !== 2 || !pair.every((n) => Number.isInteger(n) && n >= (crop ? 0 : 1) && n <= 0xffffffff)) {
      throw new Error(`For ${key}, enter ${crop ? 'nonnegative top, left offsets' : 'positive height, width'} in whole pixels.`);
    }
    hints[key] = pair;
  }
  return hints;
}

function resolvedSizeHints(hints, image, guidance) {
  const values = {};
  for (const [key] of sizeFields) {
    values[key] = hints[key] ?? (key.endsWith('top_left') ? [0, 0] : [image.height, image.width]);
    if (guidance > 1) values['negative_' + key] = hints['negative_' + key] ?? values[key];
  }
  return values;
}

// Parse standalone links before downloading the model. Canonicalize the aliases
// accepted by the SD pipeline so the corresponding picker entry stays selected.
export function wasmImageOptions(params, ancestral = true, fallback) {
  const sampler = canonicalSampler(params.get('sampler') ?? fallback ?? (ancestral ? 'euler_a' : 'euler'));
  if (!sampler) {
    throw new Error('Choose a sampler from ' + sdSamplers.join(', ') + '.');
  }
  const syntax = params.get('prompt_syntax')?.trim().toLowerCase().replace('_', '-');
  const promptSyntax = !syntax || syntax === 'none' ? 'plain' : syntax;
  if (!['plain', 'compel', 'compel-truncate'].includes(promptSyntax)) {
    throw new Error('Choose plain, compel or compel-truncate for prompt_syntax.');
  }
  const raw = params.get('image_guidance');
  const imageGuidance = raw === null ? undefined : Number(raw);
  if (raw !== null && (!raw.trim() || !Number.isFinite(imageGuidance) || imageGuidance < 0)) {
    throw new Error('Image guidance must be finite and nonnegative.');
  }
  const hints = sizeHints(Object.fromEntries(params));
  const sd = sdQuery(params);
  return { sampler, promptSyntax, imageGuidance, ...(Object.keys(hints).length ? { options: hints } : {}), ...(Object.keys(sd).length ? { sd } : {}) };
}

export class WasmImage {
  constructor(engine) {
    this.engine = engine;
  }

  defaults() {
    return { ...this.engine.sdDefaults(), native: false };
  }

  async generate(p, onStep) {
    // Keep the result independent of subsequent changes to the scale controls.
    const loras = p.loras?.map(({ id, scale }) => ({ id, scale }));
    const hints = sizeHints(p.options);
    const pairs = Object.fromEntries(Object.entries(hints).map(([key, pair]) => [key.replace(/_([a-z])/g, (_, c) => c.toUpperCase()), pair]));
    // The original input ABI treats zero as "use default". An explicit zero
    // needs the per-request option even if the host lacks the new export.
    const legacy = !this.engine.sdGenerateRequestRaw && p.imageGuidance > 0;
    const sd = p.sd || p.options || {};
    const hires = sd.hires_fix ? { ...hiresDefaults, ...sd } : null;
    if (hires && p.image) throw new Error('Hires fix applies to text-to-image generation only.');
    this.engine.sdSetInput(p.image, p.mask, { strength: p.strength || 0, imageGuidance: legacy ? p.imageGuidance : 0 });
    const image = await this.engine.sdGenerate(
      {
        prompt: p.prompt, negative: p.negative, steps: p.steps, guidance: p.guidance, seed: p.seed, width: p.width, height: p.height, loras,
        ancestral: p.ancestral, sampler: sd.sampler || p.sampler, promptSyntax: p.promptSyntax, imageGuidance: legacy ? undefined : p.imageGuidance, ...pairs,
        clipSkip: sd.clip_skip, hiresFix: hires?.hires_fix, hiresScale: hires?.hires_scale,
        hiresSteps: hires?.hires_steps, hiresStrength: hires?.hires_strength,
      },
      onStep,
    );
    if (this.engine.sdDefaults?.().xl) image.sizes = resolvedSizeHints(hints, image, p.guidance);
    if (hires || sd.clip_skip != null) Object.assign(image, sdDetails(hires ? {
      ...hires, base_width: p.width, base_height: p.height,
      hires_denoise_steps: denoiseSteps(hires.hires_steps, hires.hires_strength),
    } : sd));
    return loras?.length ? { ...image, loras } : image;
  }
}

async function appendImage(form, key, img) {
  if (img.original) appendMedia(form, key, img.original);
  else if (img.file_id || img instanceof Blob) appendMedia(form, key, img);
  else form.append(key, await (await fetch(img.url)).blob(), key + '.png');
}

export function imageSize(url) {
  return new Promise((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve({ width: el.naturalWidth, height: el.naturalHeight });
    el.onerror = () => reject(new Error('the server returned an image the browser cannot show'));
    el.src = url;
  });
}

// Unknown pipelines and older servers keep the generic input controls.
// A configured panorama adapter has a stricter contract than its base.
export function imageFeatures(model) {
  const world = model?.world_mode;
  const caps = model?.capabilities;
  const known = Array.isArray(caps) && caps.length > 0;
  const has = (key) => known && caps.includes(key);
  const layered = has('layer-decomposition');
  const upscale = has('upscaling');
  const control = model?.control_type === 'controlnet';
  const xl = model?.sd?.family === 'sdxl' || has('size-conditioning') || (!known && !!model?.cluster?.capabilities?.includes('size-conditioning'));
  const edit = control ? false : world ? world !== 'text' : !known || layered || upscale || has('image-to-image') || has('image-edit') || has('inpainting');
  const requiresImage = model?.control_type === 'flux' ? false : world ? world !== 'text' : edit && known && !has('text-to-image');
  const mask = world ? world !== 'text' : !known || has('inpainting');
  const requiresMask = world ? world === 'scene' || world === 'sky' : requiresImage && mask && !has('image-edit') && !has('image-to-image');
  // A local model and its cluster peers can advertise different adapter IDs.
  const loraIds = [...new Set([...(model?.lora_ids || []), ...(model?.cluster?.lora_ids || [])])];
  return { edit, requiresImage, mask, requiresMask, layered, upscale, xl, loraIds, strength: !known || has('image-to-image') };
}

// seed_str remains exact after JSON.parse even for seeds above 2^53.
// An explicit null marks an operation that used no seed (upscaling).
function details(item, fallbackSeed) {
  const seed = item.seed_str ?? (item.seed === undefined ? fallbackSeed : Number.isSafeInteger(item.seed) ? String(item.seed) : null);
  return {
    seed, batchSeed: item.batch_seed, node: item.node, nodeId: item.node_id, steps: item.steps, stepUnit: item.step_unit,
    requestedSteps: item.requested_steps, elapsed: item.elapsed_seconds, generation: item.generation_seconds,
    caption: item.caption, loras: item.loras, sampler: item.sampler, promptSyntax: item.prompt_syntax,
    guidance: item.guidance, imageGuidance: item.image_guidance, strength: item.strength,
    sizes: item.original_size ? sizeHints(item) : undefined,
    ...sdDetails(item),
  };
}

/// An image model of the native backend: /v1/images/generations, /v1/images/edits with an input.
export class HttpImage {
  constructor(api, model) {
    this.api = api;
    this.model = model;
    this.ctl = null;
  }

  defaults() {
    // The server applies each pipeline's own defaults when steps and guidance are left out.
    return { size: 512, steps: null, guidance: null, turbo: false, edit: 'any', native: true };
  }

  /// Streamed (`stream: true`): `onStep(i, n)` after each denoising step, `onStage(event)` while
  /// the request waits for the model or it loads.
  /// In background mode only submit the request. Pass the completed
  /// result to imageFromJob after polling by the returned ID.
  async generate(p, onStep, onStage, background = null) {
    const layered = p.layers != null;
    if (layered && (!p.image || !Number.isInteger(p.layers) || p.layers < 1 || p.layers > 8)) {
      throw new Error('Choose an image and a layer count from 1 to 8.');
    }
    this.ctl = new AbortController();
    const { signal } = this.ctl;
    const opt = (k, v) => (v === null || v === undefined || v === '' || Number.isNaN(v) ? {} : { [k]: v });
    const settings = p.scale ? { scale: p.scale } : {
      ...opt('negative_prompt', p.negative),
      ...opt('steps', p.steps),
      ...opt('guidance', p.guidance),
      ...opt('true_cfg_scale', p.trueCfg),
      ...opt('seed', p.seed),
      ...(layered ? { layers: p.layers, resolution: p.resolution ?? 640 } : p.width && p.height ? { size: `${p.width}x${p.height}` } : {}),
    };
    const count = p.layers ?? p.n ?? 1;
    if (!Number.isInteger(count) || count < 1 || count > 10) throw new Error('Choose 1 to 10 images.');
    if (!layered && count > 1) settings.n = count;
    if (p.loras?.length) settings.loras = p.image ? JSON.stringify(p.loras) : p.loras;
    if (this.api.files?.reference()) settings.file_mode = 'reference';
    if (p.control) Object.assign(settings, opt('control_scale', p.controlScale), opt('control_start', p.controlStart), opt('control_end', p.controlEnd));
    Object.assign(settings, sizeHints(p.options));
    for (const [key, value] of Object.entries(p.options || {})) {
      if (sizeKeys.includes(key)) continue;
      if (key === 'image_guidance' && !p.image) continue;
      Object.assign(settings, opt(key, value));
    }
    if (background) {
      settings.async = true;
      settings.file_mode = 'reference';
      Object.assign(settings, opt('callback_url', background.callback));
    } else settings.stream = true;
    let r;
    if (p.image) {
      const f = new FormData();
      f.append('model', this.model);
      f.append('prompt', p.scale ? '' : p.prompt || '');
      await appendImage(f, 'image', p.image);
      for (const extra of p.references || []) appendMedia(f, 'image', extra);
      if (p.mask && !layered && !p.scale) await appendImage(f, 'mask', p.mask);
      if (p.control) appendMedia(f, 'control_image', p.control);
      f.append('response_format', 'b64_json');
      if (!layered && !p.scale) Object.assign(settings, opt('strength', p.strength));
      for (const [k, v] of Object.entries(settings)) {
        f.append(k, String(v));
      }
      r = await this.api.raw('v1/images/edits', { method: 'POST', body: f, signal });
    } else {
      if (p.control) {
        const inputs = [];
        for (const file of [p.control, ...p.extraControls || []]) inputs.push(await this.api.files.dataUrl(file, signal));
        settings.control_image = inputs.length === 1 ? inputs[0] : inputs;
        if (p.controlMask) settings.mask = await this.api.files.dataUrl(p.controlMask, signal);
      }
      r = await this.api.raw('v1/images/generations', {
        method: 'POST',
        json: {
          model: this.model,
          prompt: p.prompt,
          ...settings,
          n: count,
          response_format: 'b64_json',
        },
        signal,
      });
    }
    if (background) {
      const job = await r.json();
      signal.throwIfAborted();
      return job;
    }
    const images = new Map();
    let failure = null;
    await readSse(r, (event, data) => {
      if (event === 'comment') return;
      let v;
      try {
        v = JSON.parse(data);
      } catch {
        return;
      }
      if (v.type?.endsWith('.progress')) {
        if (v.stage === 'generating') onStep?.(v.step, v.steps);
        else onStage?.(v);
      } else if (v.type?.endsWith('.completed')) {
        const index = layered ? v.layer_index : v.image_index ?? (count === 1 ? 0 : null);
        if ((!v.b64_json && !v.file_id) || !Number.isInteger(index) || index < 0 || index >= count || images.has(index)
          || (layered && (v.layers !== count || v.layer_order !== 'back_to_front'))) {
          failure = 'Unexpected image or layer sequence from the server.';
          return false;
        }
        images.set(index, v);
        if (images.size === count) return false;
      } else if (v.type === 'error' || v.error) {
        failure = (v.error && v.error.message) || 'the model failed';
        return false;
      }
    });
    if (failure) throw new Error(failure);
    if (images.size !== count) throw new Error(layered ? `Received ${images.size} of ${count} layers.` : 'The server returned no image.');
    return imageResult(images, layered, p.seed, this.api.files, signal);
  }

  stop() {
    this.ctl?.abort();
  }
}

// Unstreamed jobs carry the same per-image metadata as individual
// completion events. Validate a whole batch before using any file link.
export async function imageFromJob(result, files, signal) {
  const rows = result?.data;
  if (!Array.isArray(rows) || !rows.length || rows.length > 10) throw new Error('This job has no image result.');
  const images = new Map();
  const layered = rows.some(v => v?.layer_index != null);
  for (const [i, v] of rows.entries()) {
    const index = layered ? v?.layer_index : v?.image_index ?? i;
    if (!v?.file_id || !Number.isInteger(index) || index < 0 || index >= rows.length || images.has(index)
        || (v.n != null && v.n !== rows.length)
        || (layered && (v.layers !== rows.length || v.layer_order !== 'back_to_front'))) {
      throw new Error('Unexpected image or layer sequence from the server.');
    }
    images.set(index, v);
  }
  for (const [i, v] of images) {
    if (v.status === 'unavailable' || !linkExpired(v)) continue;
    const next = await files.lookup(v.file_id, signal);
    if (next.file_id !== v.file_id) throw new Error('The file ID changed while refreshing the image.');
    images.set(i, { ...v, ...next, size: v.size });
  }
  return imageResult(images, layered, null, files, signal);
}

async function imageResult(images, layered, seed, store, signal) {
  const files = [];
  // A job can outlive one or more of its temporary files. Preserve the
  // server's positions even if only a subset is available on retrieval.
  const slots = Array.from({ length: images.size }, (_, i) => i).filter(i => images.get(i).status !== 'unavailable');
  if (!slots.length) throw new Error('These image files have expired or been removed.');
  const missing = images.size - slots.length;
  const outputs = missing ? { files, missing, slots } : { files };
  const urls = slots.map(i => {
    const v = images.get(i);
    if (!v.file_id) return 'data:image/png;base64,' + v.b64_json;
    const file = store.remember(v, { name: `image-${i + 1}.png`, type: 'image/png' });
    files.push({ ...file });
    return file.download_url;
  });
  // Signed PNGs may be served with no-store. Decoding a second Image
  // just to measure the first file can cost a full extra download.
  const first = images.get(slots[0]);
  const dimensions = files.length && /^([1-9]\d{0,4})x([1-9]\d{0,4})$/.exec(first.size);
  const measured = first.hires_fix && [first.width, first.height].every(v => Number.isInteger(v) && v > 0 && v <= 4096);
  const size = measured ? { width: first.width, height: first.height } :
    dimensions ? { width: Number(dimensions[1]), height: Number(dimensions[2]) } : await imageSize(urls[0]);
  signal.throwIfAborted();
  const item = (url, i) => ({ ...size, ...details(images.get(slots[i]), seed), url });
  if (layered) return { ...size, ...details(images.get(slots[0]), seed), layers: urls, ...outputs };
  return { ...item(urls[0], 0), ...outputs, ...(images.size > 1 ? { batch: urls.map(item) } : {}) };
}
