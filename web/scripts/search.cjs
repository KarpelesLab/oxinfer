// Test the bundled text search tools against in-process API responses.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const model = (kind, capabilities) => ({ id: kind, kind, capabilities, source: kind, loaded: true, state: 'ready' });
const models = [model('rerank', ['rerank']), model('embedding', ['embeddings', 'rerank'])];
const docs = [{ text: 'First document', private: 'local metadata' }, { text: 'Other\nparagraph' }];
const file = json => ({ name: 'docs.jsonl', mimeType: 'application/jsonl', buffer: Buffer.from(json.map(d => JSON.stringify(d)).join('\n')) });
const vectors = [[1, 0], [0, 1], [1, 0]];

function vector(v, packed) {
  if (!packed) return v;
  const bytes = Buffer.alloc(v.length * 4);
  v.forEach((n, i) => bytes.writeFloatLE(n, 4 * i));
  return bytes.toString('base64');
}

async function smoke(page, base) {
  page.setDefaultTimeout(6000);
  const requests = [], errors = [];
  let mismatch;
  page.on('pageerror', e => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async route => {
    const req = route.request();
    const { pathname } = new URL(req.url());
    const send = json => route.fulfill({ json });
    if (pathname === '/api/web/info') return send({ oxinfer: true });
    if (pathname === '/api/web/status') return send({ role: 'user', models, downloads: [] });
    const body = req.postDataJSON();
    requests.push(body);
    if (pathname === '/v1/embeddings') {
      const data = body.input.map((_, index) => ({
        index, embedding: vector(vectors[index % 3], body.encoding_format === 'base64'),
      }));
      if (mismatch === 'dimensions') data[0].embedding = [1];
      return send({ data: data.reverse(), model: mismatch === 'model' ? 'other' : body.model, usage: { total_tokens: data.length * 5 } });
    }
    if (pathname === '/v1/rerank') return send({
      model: body.model, results: [{ index: 1, relevance_score: .83, document: body.return_documents ? body.documents[1] : undefined }],
    });
    errors.push(pathname);
    return send({});
  });

  const label = name => page.getByLabel(name, { exact: true });
  const button = name => page.getByRole('button', { name, exact: true });
  const output = page.locator('.ranked');
  const submit = async name => {
    await button(name).click();
    await output.waitFor();
    return requests.at(-1);
  };
  const download = async name => {
    const [event] = await Promise.all([page.waitForEvent('download'), button(name).click()]);
    return JSON.parse(await fs.readFile(await event.path(), 'utf8'));
  };
  await page.goto(base + '?mode=embed');
  await label('Read document file').setInputFiles(file(docs));
  await label('Query').fill('look for a passage');
  await label('Pack vectors as float32').check();
  const first = await submit('Rank by similarity');
  assert.equal(first.encoding_format, 'base64');
  assert.deepEqual(first.input, ['look for a passage', ...docs.map(d => d.text)]);
  assert.match(await output.locator('li').first().textContent(), /1\.000.*Other/s);
  const packed = await download('Save embeddings JSON');
  assert.equal(packed.data[0].embedding, vector([1, 0], true));
  const [binary] = await Promise.all([page.waitForEvent('download'), button('Save dense float32').click()]);
  assert.equal(binary.suggestedFilename(), 'embeddings-3x2.f32');
  assert.deepEqual(await fs.readFile(await binary.path()), Buffer.from(vector(vectors.flat(), true), 'base64'));
  await label('Query').fill('Another query');
  const next = await submit('Rank by similarity');
  assert.deepEqual(next.input, ['Another query']);
  await page.getByText(/2 document vectors reused, 1 query, 5 tokens/).waitFor();
  const reused = await download('Save embeddings JSON');
  assert.equal(reused.data.length, 3);
  assert.equal(reused.data[2].embedding, packed.data[0].embedding);
  assert.deepEqual(reused.oxinfer, { reused_document_vectors: 2, usage_scope: 'query' });
  await button('Forget vectors').click();
  assert.equal((await submit('Rank by similarity')).input.length, 3);
  await label('Prompt name').fill('new-template');
  const changed = await submit('Rank by similarity');
  assert.equal(changed.prompt_name, 'new-template');
  assert.equal(changed.input.length, 3);
  for (const change of ['model', 'dimensions']) {
    mismatch = change;
    await button('Rank by similarity').click();
    await page.getByText(/The model changed/).waitFor();
    assert.equal(await button('Forget vectors').count(), 0);
    mismatch = undefined;
    assert.equal((await submit('Rank by similarity')).input.length, 3);
  }
  await label('Reuse document vectors for new queries').uncheck();
  assert.equal((await submit('Rank by similarity')).input.length, 3);
  assert.equal(await button('Forget vectors').count(), 0);
  await label('Embeddings only').check();
  await page.getByRole('combobox', { name: 'Input format' }).selectOption('json');
  await label('Documents').fill('[[-1]]');
  assert(await button('Embed documents').isDisabled());
  await label('Documents').fill('[["invalid"]]');
  await page.getByText(/Document 1 needs token IDs/).waitFor();
  await label('Documents').fill('[[1, 2, 4294967295], "z"]');
  const tokens = await submit('Embed documents');
  assert.deepEqual(tokens.input, [[1, 2, 4294967295], 'z']);
  assert.match(await output.innerText(), /3 token IDs/);
  await label('Documents').fill(JSON.stringify(Array(2048).fill('line')));
  const full = await submit('Embed documents');
  assert.equal(full.input.length, 2048);
  assert.equal(await output.locator('li').count(), 25);
  await button('Next').click();
  await page.getByText('26–50 of 2048').waitFor();
  await label('Embeddings only').uncheck();
  assert(await button('Rank by similarity').isDisabled(), 'leave one slot for the query');
  await page.setViewportSize({ width: 340, height: 800 });
  assert(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  const rail = page.locator('nav .rail');
  const more = button('More Tools pages');
  const earlier = button('Earlier Tools pages');
  await more.waitFor();
  assert(await earlier.isDisabled());
  assert(await rail.evaluate(el => el.clientHeight < 60));
  await more.click();
  assert(await earlier.isEnabled());
  await earlier.click();
  assert(await earlier.isDisabled());
  await page.getByRole('link', { name: 'Rerank', exact: true }).click();
  await page.getByRole('link', { name: 'Text tools', exact: true }).click();
  await page.getByRole('heading', { name: 'Tokenize', exact: true }).waitFor();
  await page.waitForFunction(() => {
    const rail = document.querySelector('nav .rail');
    const current = rail.querySelector('a[aria-current]').getBoundingClientRect();
    const box = rail.getBoundingClientRect();
    return current.left >= box.left && current.right <= box.right;
  });
  await page.goBack();
  await page.getByRole('heading', { name: 'Rerank documents' }).waitFor();
  await page.setViewportSize({ width: 1280, height: 800 });
  await more.waitFor({ state: 'hidden' });

  await page.goto(base + '?mode=rerank');
  await label('Read document file').setInputFiles(file(docs));
  await label('Top results').fill('1');
  const plain = await submit('Rank by relevance');
  assert.deepEqual(plain.documents, docs.map(d => d.text));
  assert.equal(plain.return_documents, undefined);
  assert.doesNotMatch(JSON.stringify(plain), /local metadata/);
  await label('Include documents in ranking JSON').check();
  const rich = await submit('Rank by relevance');
  assert.deepEqual(rich.documents, docs);
  assert.deepEqual(rich.rank_fields, ['text']);
  assert.equal(rich.top_n, 1);
  assert.equal(rich.return_documents, true);
  assert.deepEqual((await download('Save ranking JSON')).results[0].document, docs[1]);
  await page.locator('aside select').first().selectOption('embedding');
  const hybrid = await submit('Rank by relevance');
  assert.equal(hybrid.model, 'embedding');
  assert.deepEqual(hybrid.weights, { dense: 1, sparse: 0, colbert: 0 });
  await label('Documents').fill('{"text":"one"}\n{}');
  assert(await button('Rank by relevance').isDisabled());
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({ root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 } });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    await smoke(await browser.newPage(), vite.resolvedUrls.local[0]);
    console.log('Packed vectors, token arrays, structured documents, ranking and pagination passed.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
