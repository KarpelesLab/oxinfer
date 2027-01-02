// Optional component smoke, run like chromium.cjs with Playwright on NODE_PATH.
// Vite mounts each real view in isolation. The only POST is answered in-process.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

async function smoke(page, url) {
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const requests = [];
  const calls = [];
  let release;
  const held = new Promise((resolve) => (release = resolve));
  await page.route('**/v1/**', async (route) => {
    calls.push(new URL(route.request().url()).pathname);
    const body = route.request().postDataJSON();
    requests.push(body);
    if (body.state === 'wait') await held;
    if (body.model === 'router') {
      await route.fulfill({ json: {
        model: body.model, options: body.options, probabilities: [0.1, 0.9],
        choice: body.options[1], choice_index: 1, confidence: 0.8, usage: { prompt_tokens: 102 },
      } });
      return;
    }
    await route.fulfill({ json: {
      model: body.model,
      answers: {
        department: { type: 'choice', choice: 'technical', confidence: 0.9, probabilities: { billing: 0.1, technical: 0.9 } },
        urgency: { type: 'score', score: 1.8, legend: { 0: 'Can wait', 1: 'This week', 2: 'Today' }, probabilities: { 0: 0, 1: 0.2, 2: 0.8 } },
        outage: { type: 'noul', noul: 0.75 },
      },
      usage: { input_tokens: 42, output_tokens: 0 },
    } });
  });
  const button = (name) => page.getByRole('button', { name, exact: true });
  const run = button('Run decisions');
  const alert = page.getByRole('alert');
  const files = page.locator('input[type=file]');
  const record = page.getByRole('textbox', { name: 'Record', exact: true });
  await page.goto(url);
  await run.click();
  await page.getByText('90% confidence', { exact: false }).waitFor();
  assert.equal(requests[0].model, 'clef');
  assert.equal(requests[0].questions.department.criteria.billing, 'Payments or invoices');
  assert.deepEqual(requests[0].questions.urgency.criteria, ['Can wait', 'This week', 'Today']);
  assert.equal(requests[0].questions.outage.type, 'noul');
  assert.match(await page.locator('#answers-h').locator('..').textContent(), /Expected level 1.8 of 2.*75% probability of yes/);
  await page.getByLabel('Interpret as JSON').check();
  await run.click();
  assert.match(await alert.innerText(), /valid JSON/);
  await record.fill('{"ticket":7}');
  await button('Add question').click();
  await page.getByPlaceholder('Name', { exact: true }).last().fill('department');
  await run.click();
  assert.match(await alert.innerText(), /unique name/);
  await button('Remove question 4').click();
  assert.equal(requests.length, 1);
  await files.setInputFiles(['image/png', 'video/mp4'].map((mimeType) => ({
    name: 'sample.' + mimeType.split('/')[1], mimeType, buffer: Buffer.from('test'),
  })));
  await page.getByText('Record limits').click();
  await page.getByLabel('State tokens').fill('-1');
  await run.click();
  assert.match(await alert.innerText(), /nonnegative whole/);
  await page.getByLabel('State tokens').fill('256');
  await page.getByLabel('Tokens per record').fill('4096');
  await page.getByLabel('Tokens per image').fill('70');
  await run.click();
  await page.locator('#answers-h').waitFor();
  assert.equal(requests[1].max_state_tokens, 256);
  assert.equal(requests[1].max_length, 4096);
  assert.equal(requests[1].max_soft_tokens, 70);
  assert.deepEqual(requests[1].state, { ticket: 7 });
  assert.deepEqual(requests[1].images, ['data:image/png;base64,dGVzdA==']);
  assert.deepEqual(requests[1].videos, ['data:video/mp4;base64,dGVzdA==']);
  await button('Remove sample.png').click();
  await button('Remove sample.mp4').click();
  await page.getByLabel('Interpret as JSON').uncheck();
  await record.fill('wait');
  await Promise.all([page.waitForRequest('**/v1/systemone'), run.click()]);
  await record.fill('changed');
  release();
  await run.waitFor();
  assert.equal(await page.locator('#answers-h').count(), 0);
  await page.setViewportSize({ width: 360, height: 700 });
  const fits = () => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth);
  assert(await fits());
  await page.goto(url + '?report');
  const top = Array.from({ length: 51 }, (_, i) => ({ gene: 'label-' + i, lfc: -i, expression: 0, control: i }));
  const report = JSON.stringify({ object: 'perturbation', model: 'sample', top });
  await files.setInputFiles({ name: 'result.json', mimeType: 'application/json', buffer: Buffer.from(report) });
  await page.getByText('label-49').waitFor();
  assert.equal(await page.locator('tbody tr').count(), 50);
  await button('Next').click();
  assert.equal(await page.locator('tbody th').innerText(), 'label-50');
  assert(await fits());
  assert(await page.locator('table').evaluate((table) => table.getBoundingClientRect().right <= innerWidth));
  await page.getByLabel('Or paste JSON').fill('{"object":"perturbation","top":[{}]}');
  await button('View report').click();
  assert.match(await alert.innerText(), /Row 1/);
  assert.equal(await page.locator('tbody tr').count(), 0);
  await button('Clear').click();
  assert.deepEqual(calls, Array(3).fill('/v1/systemone'));
  await page.goto(url + '?router');
  await page.getByText('Choose from up to 5 options', { exact: false }).waitFor();
  assert.equal(await files.count(), 0);
  await page.getByLabel('Interpret as JSON').check();
  await record.fill('{}');
  await run.click();
  assert.match(await alert.innerText(), /at least one field/);
  await record.fill('{"locale":"ja","latest":"こんにちは"}');
  const choices = page.getByLabel('Options, one per line');
  await choices.fill('a\nb\nc\nd\ne\nf');
  await run.click();
  assert.match(await alert.innerText(), /1 to 5 choices/);
  await choices.fill('yes\nno');
  await run.click();
  await page.getByText('80% confidence', { exact: false }).waitFor();
  await page.evaluate(() => window.refreshModels());
  assert.equal(await page.locator('#answers-h').count(), 1);
  assert.equal(calls[3], '/v1/decide');
  assert.equal(requests[3].kind, 'choice');
  assert.deepEqual(requests[3].options, ['yes', 'no']);
  assert.deepEqual(Object.keys(requests[3].state), ['locale', 'latest']);
  assert(await fits());
  assert.deepEqual(errors, []);
}

async function main() {
  const { createServer, normalizePath } = await import('vite');
  const root = path.resolve(__dirname, '..');
  const vite = await createServer({
    root, mode: 'native', base: '/', server: { host: '127.0.0.1', port: 0 },
    plugins: [{
      name: 'mount-decision-views',
      enforce: 'pre',
      transform(_, id) {
        if (id !== normalizePath(path.join(root, 'src/main.js'))) return;
        return `
          import { createApp } from 'vue';
          import './styles/main.css';
          import { HttpApi } from './lib/api.js';
          import { store } from './lib/native.js';
          import DecisionView from './components/DecisionView.vue';
          import PerturbationView from './components/PerturbationView.vue';
          store.api = new HttpApi({});
          store.status = { role: 'user', models: location.search === '?router' ? [
            { id: 'router', kind: 'chat', capabilities: ['decisions', 'choice'], max_options: 5, loaded: true, state: 'ready' }
          ] : [
            { id: 'clef', kind: 'chat', source: 'Cloudflare/clef-2', capabilities: ['decisions'], systemone: true, loaded: true, state: 'ready' }
          ] };
          window.refreshModels = () => {
            store.status = { ...store.status, models: store.status.models.map((m) => ({ ...m })) };
          };
          createApp(location.search === '?report' ? PerturbationView : DecisionView).mount('#app');`;
      },
    }],
  });
  let browser;
  try {
    await vite.listen();
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage({ locale: 'en-US' }), vite.resolvedUrls.local[0]);
    console.log('Decision form and local report viewer passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
