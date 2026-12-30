// Image generation sessions behind one interface (see ImageStudio.vue): the Stable Diffusion
// pipeline of the wasm engine in this tab, or an image model of the native backend.
//
//   session.defaults() -> { size, steps, guidance, turbo, edit, native }
//   session.generate({ prompt, negative, steps, guidance, seed, width, height, ancestral,
//                      image, mask, strength, imageGuidance }, onStep(i, n))
//     -> { width, height, rgb } or { width, height, url }
// image / mask: { width, height, rgb, url } as ImageStudio decodes them (url: a PNG data URL).

import { readSse } from './api.js';

export class WasmImage {
  constructor(engine) {
    this.engine = engine;
  }

  defaults() {
    return { ...this.engine.sdDefaults(), native: false };
  }

  async generate(p, onStep) {
    this.engine.sdSetInput(p.image, p.mask, { strength: p.strength || 0, imageGuidance: p.imageGuidance || 0 });
    return this.engine.sdGenerate(
      { prompt: p.prompt, negative: p.negative, steps: p.steps, guidance: p.guidance, seed: p.seed, width: p.width, height: p.height, ancestral: p.ancestral },
      onStep,
    );
  }
}

async function pngBlob(img) {
  return (await fetch(img.url)).blob();
}

function imageSize(url) {
  return new Promise((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve({ width: el.naturalWidth, height: el.naturalHeight });
    el.onerror = () => reject(new Error('the server returned an image the browser cannot show'));
    el.src = url;
  });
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
  async generate(p, onStep, onStage) {
    this.ctl = new AbortController();
    const opt = (k, v) => (v === null || v === undefined || v === '' || Number.isNaN(v) ? {} : { [k]: v });
    const settings = {
      ...opt('negative_prompt', p.negative),
      ...opt('steps', p.steps),
      ...opt('guidance', p.guidance),
      ...opt('true_cfg_scale', p.trueCfg),
      ...opt('seed', p.seed),
      ...(p.width && p.height ? { size: `${p.width}x${p.height}` } : {}),
    };
    let r;
    if (p.image) {
      const f = new FormData();
      f.append('model', this.model);
      f.append('prompt', p.prompt);
      f.append('image', await pngBlob(p.image), 'image.png');
      if (p.mask) f.append('mask', await pngBlob(p.mask), 'mask.png');
      f.append('response_format', 'b64_json');
      f.append('stream', 'true');
      for (const [k, v] of Object.entries({ ...settings, ...opt('strength', p.strength) })) {
        f.append(k, String(v));
      }
      r = await this.api.raw('v1/images/edits', { method: 'POST', body: f, signal: this.ctl.signal });
    } else {
      r = await this.api.raw('v1/images/generations', {
        method: 'POST',
        json: {
          model: this.model,
          prompt: p.prompt,
          ...settings,
          n: 1,
          response_format: 'b64_json',
          stream: true,
        },
        signal: this.ctl.signal,
      });
    }
    let b64 = null;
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
        b64 = v.b64_json;
        return false;
      } else if (v.type === 'error' || v.error) {
        failure = (v.error && v.error.message) || 'the model failed';
        return false;
      }
    });
    if (failure) throw new Error(failure);
    const url = b64 ? `data:image/png;base64,${b64}` : null;
    if (!url) throw new Error('the server returned no image');
    return { ...(await imageSize(url)), url };
  }

  stop() {
    this.ctl?.abort();
  }
}
