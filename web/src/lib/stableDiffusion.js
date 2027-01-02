// Canonical wire names, with spelling familiar from diffusion UIs.
const samplers = {
  euler: 'Euler',
  euler_a: 'Euler ancestral',
  euler_trailing: 'Euler (trailing)',
  euler_a_trailing: 'Euler ancestral (trailing)',
  lcm: 'LCM',
  dpmpp_2m: 'DPM++ 2M (DPMS)',
  dpmpp_2m_karras: 'DPM++ 2M Karras',
  dpmpp_2m_sde_karras: 'DPM++ 2M SDE Karras',
  unipc: 'UniPC',
  ddim: 'DDIM',
  kdpm2: 'KDPM2',
};

export const sdSamplers = Object.keys(samplers);
export const legacySamplers = ['euler', 'euler_a', 'euler_trailing', 'euler_a_trailing', 'lcm'];
export const samplerLabel = id => Object.hasOwn(samplers, id) ? samplers[id] : id;
// Mirror sd::Sampler::parse for links that use names from other UIs.
const samplerKey = name => name.toLowerCase().replace(/[_\s'’-]/g, '').replaceAll('+', 'p');
const aliases = new Map(sdSamplers.map(id => [samplerKey(id), id]));
for (const [id, spellings] of Object.entries({
  euler_a: ['Euler ancestral'], euler_a_trailing: ['Euler ancestral trailing'],
  dpmpp_2m: ['DPMS', 'DPM++', 'DPMSolver++', 'DPMSolver++ 2M', 'DPMSolverMultistepScheduler'],
  dpmpp_2m_karras: ['DPMSolver++ 2M Karras'],
  dpmpp_2m_sde_karras: ['DPMSolver++ 2M SDE Karras', 'Spot’s DPM++ 2M SDE Karras'],
  unipc: ['UniPC2', 'UniPCMultistepScheduler'], ddim: ['DDIMScheduler'], kdpm2: ['DPM2', 'KDPM2DiscreteScheduler'],
})) {
  for (const spelling of spellings) aliases.set(samplerKey(spelling), id);
}
export const canonicalSampler = name => aliases.get(samplerKey(name));
export const samplerHelp = {
  dpmpp_2m: 'DPM++ 2M uses previous denoising predictions. Use Karras to change the noise schedule.',
  dpmpp_2m_karras: 'Karras changes the spacing between noise levels. This variant uses the DPM++ 2M solver.',
  dpmpp_2m_sde_karras: 'Adds noise during denoising with a Karras schedule. Keep the seed to repeat the same settings.',
  unipc: 'UniPC combines prediction and correction across steps.',
  ddim: 'DDIM follows a deterministic denoising path from the seeded noise.',
  kdpm2: 'KDPM2 evaluates an intermediate noise level, so each step can take longer.',
  lcm: 'Use an LCM model or LCM-LoRA. Start with 4 steps and guidance 1.',
  euler_a: 'Euler ancestral adds fresh noise at each step.',
};
export const hiresDefaults = { hires_scale: 1.5, hires_steps: 36, hires_strength: .5 };

export function sdDefaults() {
  return { sampler: '', clip_skip: '', hires_fix: false, ...hiresDefaults };
}

export function wasmSdInfo(info) {
  const extended = info.clipSkipMax != null;
  return {
    family: info.xl ? 'sdxl' : info.clipSkipMax ? 'sd1' : extended ? 'sd2' : '',
    hires_fix: !!info.hiresSupported,
    clip_skip_max: info.clipSkipMax,
    ...(info.size ? { default_size: info.size } : {}),
    size_multiple: info.sizeMultiple || 64,
    samplers: extended ? sdSamplers : legacySamplers,
  };
}

// Match the native image-to-image schedule. Its small tolerance avoids
// dropping a step when decimal strengths round down in single precision.
export const denoiseSteps = (steps, strength) => Math.floor(steps * Math.fround(strength) + .0001);

// Pipeline::edit_size uses the aspect ratio at the model's default area,
// rounded to 64 even when a smaller UNet also accepts other multiples.
export function sdEditSizes(sd, image) {
  if (!sd || !image) return null;
  const { width, height } = image;
  const multiple = sd.size_multiple || 64;
  const nearest = n => Math.max(64, Math.min(4096, Math.round(n / multiple) * multiple));
  const match = { width: nearest(width), height: nearest(height) };
  const ratio = Math.sqrt(Math.max(1, width) / Math.max(1, height));
  const side = ratio => Math.max(1, Math.round(sd.default_size * ratio / 64)) * 64;
  const auto = sd.default_size && { width: side(ratio), height: side(1 / ratio) };
  return { auto, match, exact: width === match.width && height === match.height };
}

export function sdPlan(draft, sd, { editing = false, width, height, steps: baseSteps, strength: editStrength } = {}) {
  const options = {};
  const fail = error => ({ error });
  if (!sd) return { options };
  if (draft.sampler) {
    if (!(sd.samplers || legacySamplers).includes(draft.sampler)) return fail('This pipeline does not offer the selected sampler.');
    options.sampler = draft.sampler;
  }
  if (draft.clip_skip !== '' && draft.clip_skip != null) {
    if (!sd.clip_skip_max) return fail('CLIP skip needs a compatible Stable Diffusion 1.x model.');
    if (!Number.isInteger(draft.clip_skip) || draft.clip_skip < 1 || draft.clip_skip > sd.clip_skip_max) {
      return fail('Choose a whole CLIP skip value from 1 to ' + sd.clip_skip_max + '.');
    }
    options.clip_skip = draft.clip_skip;
  }
  const multiple = sd.size_multiple || 64;
  const explicit = width != null || height != null;
  if (explicit && ![width, height].every(v => Number.isInteger(v) && v >= 64 && v <= 4096 && v % multiple === 0)) {
    return fail('Choose width and height from 64 to 4096 pixels in multiples of ' + multiple + '.');
  }
  if (baseSteps != null && baseSteps !== '' && (!Number.isInteger(baseSteps) || baseSteps < 1)) {
    return fail('Enter a positive whole number of steps.');
  }
  // Keep the second pass draft while switching between text and edits.
  if (editing) {
    if (editStrength != null) {
      if (!Number.isFinite(editStrength) || editStrength <= 0 || editStrength > 1) return fail('Choose a strength greater than 0 and at most 1.');
      if (baseSteps && !denoiseSteps(baseSteps, editStrength)) return fail('Increase the strength or steps to run at least one denoising step.');
    }
    return { options };
  }
  if (!draft.hires_fix) return { options };
  if (!sd.hires_fix) return fail('Hires fix needs a compatible Stable Diffusion 1.x text-to-image model.');
  const { hires_scale: scale, hires_strength: strength, hires_steps: steps } = draft;
  if (!Number.isFinite(scale) || scale <= 1 || scale > 4) return fail('Choose a scale greater than 1 and at most 4.');
  if (!Number.isInteger(steps) || steps < 1 || steps > 200) return fail('Choose 1 to 200 steps for the second schedule.');
  if (!Number.isFinite(strength) || strength <= 0 || strength > 1) return fail('Choose a strength greater than 0 and at most 1.');
  const denoise = denoiseSteps(steps, strength);
  if (!denoise) return fail('Increase the strength or schedule length to run at least one denoising step.');
  const side = length => Math.round(length * scale / multiple) * multiple;
  const target = explicit ? { width: side(width), height: side(height) } : null;
  if (target && Math.max(target.width, target.height) > 4096) {
    return fail('The second pass exceeds 4096 pixels. Lower the base size or scale.');
  }
  if (target && target.width === width && target.height === height) return fail('This scale rounds back to the base size. Choose a larger scale.');
  Object.assign(options, { hires_fix: true, hires_scale: scale, hires_strength: strength, hires_steps: steps });
  return { options, target, denoise };
}

// Standalone WASM links are parsed before any weights are downloaded.
// Check compatibility with the loaded pipeline separately.
export function sdQuery(params) {
  const request = {};
  const toggle = params.get('hires_fix');
  if (toggle != null && !['0', '1', 'false', 'true'].includes(toggle)) throw new Error('Use 1 or 0 for hires_fix.');
  if (toggle === '1' || toggle === 'true' || (toggle == null && Object.keys(hiresDefaults).some(name => params.has(name)))) {
    Object.assign(request, { hires_fix: true, ...hiresDefaults });
  }
  for (const name of ['clip_skip', ...Object.keys(hiresDefaults)]) {
    if (!params.has(name)) continue;
    if (name !== 'clip_skip' && !request.hires_fix) throw new Error('Add hires_fix=1 to use ' + name + '.');
    const raw = params.get(name).trim();
    if (!raw || !Number.isFinite(Number(raw))) throw new Error('Enter a number for ' + name + '.');
    request[name] = Number(raw);
  }
  if (request.hires_fix && (params.get('image') || params.get('mask'))) throw new Error('Hires fix takes a text prompt only.');
  const plan = sdPlan(request, { hires_fix: true, clip_skip_max: 12 });
  if (plan.error) throw new Error(plan.error);
  return request;
}

export function sdDetails(item) {
  const result = {};
  if (item.clip_skip != null) result.clipSkip = item.clip_skip;
  if (item.hires_fix) result.hires = {
    baseWidth: item.base_width, baseHeight: item.base_height,
    scale: item.hires_scale, strength: item.hires_strength,
    steps: item.hires_steps, denoise: item.hires_denoise_steps,
  };
  return result;
}
