// Guided SD and language adapter setup against the embedded app.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, base) {
  page.setDefaultTimeout(6000);
  const model = (name, kind, capabilities) => ({
    model: 'org/' + name, family_name: name, family: name, kind, capabilities, servable: true,
    params_b: 3, download_gb: 2, variants: [{ label: 'bf16', memory_gb: 4, runs_on: 'gpu' }],
  });
  const models = [model('sdxl', 'image', ['text-to-image', 'size-conditioning']),
    model('chat', 'chat', ['text']), model('editor', 'image', ['image-edit', 'inpainting']),
    model('isolator', 'audio', ['audio-input', 'voice-isolation'])];
  const errors = [], loads = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname } = new URL(req.url());
    const send = json => route.fulfill({ json });
    if (pathname === '/api/web/info') return send({ oxinfer: true });
    if (pathname === '/api/web/status') return send({ role: 'admin', admin: true, models: [], downloads: [] });
    if (pathname === '/api/web/catalog') return send({ calibrated: true, hardware: { memory_gb: 16 }, models });
    if (pathname === '/api/web/cache') return send({ entries: [] });
    if (pathname === '/api/web/plan') return send({ missing: 0, files: [], total: 2e9, free: 1e11, fits: true });
    if (pathname === '/api/web/models/load') {
      const body = req.postDataJSON();
      loads.push(body);
      return send({ id: body.model });
    }
    if (pathname !== '/api/web/update') errors.push(pathname);
    return send({});
  });
  const button = name => page.getByRole('button', { name, exact: true });
  const dialog = page.getByRole('dialog');
  const text = name => dialog.getByText(name, { exact: true });
  const field = name => dialog.getByLabel(name, { exact: true });
  const load = dialog.getByRole('button', { name: 'Load', exact: true });
  const submit = async () => {
    await Promise.all([page.waitForResponse('**/api/web/models/load'), load.click()]);
    await button('Close').click();
    return loads.at(-1);
  };
  await page.goto(base + '?mode=models');
  await button('Set up org/sdxl').click();
  await text('Stable Diffusion LoRAs and caches').click();
  await button('Add fixed adapter').click();
  assert.ok(await load.isDisabled());
  await field('Fixed adapter 1').fill('/fixed,one.safetensors');
  await field('Fixed scale 1').fill('0.35');
  await button('Add fixed adapter').click();
  await field('Fixed adapter 2').fill('/fixed-two.safetensors');
  await button('Move up').click();
  await button('Register adapter').click();
  await field('Adapter ID 1').fill('ink');
  await field('Adapter file 1').fill('/style/ink.safetensors');
  await button('Register adapter').click();
  await field('Adapter ID 2').fill('ink');
  await text('Duplicate adapter ID ink.').waitFor();
  await field('Adapter ID 2').fill('film');
  await field('Adapter file 2').fill('/style/film.safetensors');
  await field('Mix cache size (MiB)').fill('400');
  await field('CLIP cache (0–16)').fill('2');
  await button('Prepare a mix').click();
  await button('Add to mix').click();
  await field('Mix 1 scale 2').fill('0');
  assert.ok(await load.isDisabled());
  await field('Mix 1 scale 1').fill('0.4');
  await field('Mix 1 scale 2').fill('-0.7');
  await button('Move up').last().click();
  await button('Prepare a mix').click();
  await text('Increase the mix cache to hold all 2 prepared mixes.').waitFor();
  await field('Mix cache (0–16)').fill('3');
  await field('Adapter ID 1').fill('etched');
  await page.setViewportSize({ width: 320, height: 820 });
  assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth));
  assert.deepEqual(await submit(), { model: 'org/sdxl', options: [
    'lora=/fixed-two.safetensors:1', 'lora.etched=/style/ink.safetensors', 'lora.film=/style/film.safetensors',
    'lora_cache=3', 'clip_cache=2', 'lora_cache_mb=400', 'lora_warm=film:-0.7+etched:0.4|etched:1', 'lora=/fixed,one.safetensors:0.35',
  ] });
  await button('Set up org/chat').click();
  await text('Language LoRAs').click();
  await button('Add fixed adapter').click();
  await field('Fixed adapter 1').fill('/models/peft');
  await field('Merge into the weights at load').check();
  assert.deepEqual(await submit(), { model: 'org/chat', options: { lora: '/models/peft:1', lora_merge: 'on' } });
  await button('Set up org/editor').click();
  await load.waitFor();
  assert.equal(await dialog.locator('.adapters').count(), 0);
  await button('Close').click();
  await button('Set up org/isolator').click();
  await text('Voice isolation checkpoint').click();
  await dialog.getByRole('combobox', { name: 'Processing mode' }).selectOption('streaming');
  await dialog.getByRole('combobox', { name: 'Weight precision' }).selectOption('bf16');
  await dialog.getByRole('combobox', { name: 'Device' }).selectOption('cpu');
  await text('Name and options').click();
  await dialog.getByLabel(/Model options/).fill('f32_weights=true');
  assert.ok(await load.isDisabled());
  await dialog.getByLabel(/Model options/).fill('');
  assert.deepEqual(await submit(), { model: 'org/isolator', options: { mode: 'streaming', precision: 'bf16', device: 'cpu' } });
  await page.getByLabel('Model spec', { exact: true }).fill('/models/custom');
  await button('Set up…').click();
  await text('LoRA adapters').click();
  await dialog.getByRole('combobox', { name: 'Adapter target' }).selectOption('image');
  assert.equal(await text('Performance and memory').count(), 0);
  await button('Register adapter').click();
  await field('Adapter ID 1').fill('local');
  await field('Adapter file 1').fill('/srv/models/local.safetensors');
  assert.deepEqual(await submit(), { model: '/models/custom', options: { kind: 'image', 'lora.local': '/srv/models/local.safetensors' } });
  assert.deepEqual(errors, []);
}
async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Adapter registration, ordered mixes, cache limits, language and custom checkpoints passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
