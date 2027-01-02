// Run after npm run build:native with Playwright on NODE_PATH. Exercise the
// embedded bundle with API fixtures only. No model weights or external hosts.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

const model = (id, kind, capabilities, options) => ({ id, source: id, kind, capabilities, loaded: true, state: 'ready', ...options });
const models = [
  model('janus', 'image', ['text', 'image-input', 'text-to-image']),
  model('bagel', 'image', ['text', 'image-input', 'text-to-image', 'image-edit']),
  model('judge', 'chat', ['text', 'decisions', 'image-input']),
  model('control', 'image', ['text-to-image', 'inpainting', 'control'], { control_type: 'controlnet' }),
  model('flux', 'image', ['image-to-image', 'inpainting', 'control'], { control_type: 'flux' }),
  model('editor', 'image', ['text-to-image', 'image-edit']),
  model('sd', 'image', ['text-to-image', 'image-to-image', 'inpainting', 'size-conditioning'], { lora_ids: ['ink'] }),
  model('clone', 'speech', ['voice-cloning'], { voice_reference_text: true }),
  model('small', 'speech', ['text', 'text-to-speech', 'text-to-audio', 'audio-input', 'speech-to-text', 'voice-cloning', 'translation'], { voice_reference_text: false }),
  model('haru', 'speech', ['speech-to-speech'], { audio_out: 'haru' }),
  model('omni', 'chat', ['text', 'speech-to-speech', 'image-input', 'audio-input'], { audio_out: 'lfm3_omni' }),
  model('sky', 'computer-use', ['image-input', 'computer-use'], { source: 'Accio-Lab/SkyCUA-27B', runtime: 'skycua' }),
  model('scan', 'ocr', ['ocr']), model('depth', 'depth'), model('segment', 'segmentation'),
  model('ltx', 'video', ['text-to-video', 'image-input', 'audio-input', 'video-input'], { video_pipeline: 'ltx' }),
  model('h3', 'video', ['image-input', 'audio-input', 'video-input'], { video_pipeline: 'h3' }),
  model('magi2-preview', 'video', ['text-to-video', 'image-input'], { video_pipeline: 'magi2-preview' }),
  model('magi-text', 'video', ['text-to-video'], { video_pipeline: 'magi2-preview' }),
];
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=', 'base64');
const wav = Buffer.from('UklGRiYAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQIAAAAAAA==', 'base64');
const video = 'video_' + 'a'.repeat(32) + '_' + 'b'.repeat(32);
const file = (id, type = 'image/png') => ({
  file_id: 'file-' + id, download_url: '/v1/files/file-' + id + '/content?signature=download',
  status: 'ready', expires_at: Math.floor(Date.now() / 1000) + 300, content_type: type, bytes: 100,
});
const sse = (rows) => ({ contentType: 'text/event-stream', body: rows.map((v) => 'data: ' + JSON.stringify(v) + '\n\n').join('') });

async function smoke(page, url) {
  page.setDefaultTimeout(6000);
  const errors = [];
  const remote = (id) => ({
    ...models.find((m) => m.id === id), loaded: [{ name: 'worker' }], loading: [], members: [],
    usable: true, listed: true, state: 'loaded', disk: [],
  });
  const sd = { ...remote('sd'), lora_ids: ['ink', 'light', 'line', 'pen', 'flat', 'film', 'snow', 'autumn', 'oil'] };
  const requests = {};
  const uploads = [];
  const downloads = [];
  const deleted = [];
  const videos = [];
  let latestVideo;
  let supported = true;
  let holdImage, finishImage, holdAudio, finishAudio;
  let login = false, failVoices = true, holdTranscript, finishTranscript;
  page.on('pageerror', (e) => errors.push(e.message));
  await page.route(/\/(api|v1)\//, async (route) => {
    const req = route.request();
    const { pathname, searchParams } = new URL(req.url());
    const send = (json) => route.fulfill({ json });
    const key = req.headers().authorization;
    const signed = searchParams.get('signature');
    if (signed && key) errors.push('signed request leaked authorization');
    if (!signed && pathname.startsWith('/v1/') && key !== 'Bearer user-key') errors.push('missing authorization on ' + pathname);
    if (pathname === '/api/web/info') return send({ oxinfer: true, features: { world: true, files: supported && key === 'Bearer user-key', file_max_bytes: 10000000 } });
    if (pathname === '/api/web/status' && login && key !== 'Bearer user-key') return route.fulfill({ status: 401, json: { error: { message: 'No key' } } });
    if (pathname === '/api/web/status') return send({ role: 'user', models: models.filter((m) => m.id !== 'control'), downloads: [], cluster: 1 });
    if (pathname === '/v1/cluster/models') return send({ members: [{ name: 'edge' }, { name: 'worker' }], models: [remote('control'), sd], downloads: [] });
    if (pathname === '/v1/files') {
      const data = req.postDataJSON();
      const id = String(uploads.length + 1);
      uploads.push(data);
      return send({ file_id: 'file-' + id, upload_url: '/v1/files/file-' + id + '/upload?signature=upload', status: 'pending' });
    }
    if (pathname.startsWith('/v1/files/')) {
      const id = pathname.split('/')[3].slice(5);
      if (req.method() === 'PUT') {
        const meta = uploads[Number(id) - 1];
        if (signed !== 'upload' || !req.postDataBuffer().equals(meta.content_type === 'audio/wav' ? wav : png)) errors.push('invalid PUT');
        return send({ ...file(id), ...meta });
      }
      if (req.method() === 'DELETE') { deleted.push(id); return send({ deleted: true }); }
      if (signed === 'download') {
        downloads.push(id);
        if (id === 'depth') return route.fulfill({ body: Buffer.from([0, 0, 128, 63]), contentType: 'application/octet-stream' });
        if (['2', 'clip1', 'clip2', 'reply'].includes(id)) return route.fulfill({ body: wav, contentType: 'audio/wav' });
        return route.fulfill({ body: png, contentType: 'image/png' });
      }
      return send(file(id));
    }
    if (pathname === '/v1/audio/voices' && failVoices) {
      failVoices = false;
      return route.fulfill({ status: 503, json: { error: { message: 'Model is starting' } } });
    }
    if (pathname === '/v1/audio/voices' && searchParams.get('model') === 'small') return send({ family: 'zonos3_small', data: [] });
    if (pathname === '/v1/audio/voices') return send({ family: 'drama', data: [{ id: '0', name: 'Speaker' }] });
    if (pathname === '/v1/videos' && req.method() === 'GET') return send({ data: latestVideo ? [latestVideo] : [] });
    if (pathname.endsWith('/events')) return route.fulfill(sse([]));
    if (pathname === '/v1/videos/' + video + '/content') {
      if (!supported) errors.push('opened a previous video without a selection');
      if (searchParams.get('file_mode') !== 'reference') errors.push('video mode');
      return send(file('movie', 'video/mp4'));
    }
    const body = req.headers()['content-type']?.includes('multipart/form-data')
      ? await new Response(req.postDataBuffer(), { headers: { 'content-type': req.headers()['content-type'] } }).formData()
      : req.postDataJSON();
    requests[pathname] = body;
    switch (pathname) {
      case '/v1/chat/completions':
        if (body.audio) return send({ choices: [{ message: { audio: { ...file('reply', 'audio/wav'), transcript: 'Welcome!' } } }] });
        if (body.logprobs) return route.fulfill(sse([
          { choices: [{ delta: { content: 'Answer' }, logprobs: { content: [{ token: 'Answer', logprob: Math.log(0.5), bytes: [65, 110, 115, 119, 101, 114],
            top_logprobs: [{ token: 'Answer', logprob: Math.log(0.5) }, { token: '<img>', logprob: Math.log(0.25) }] }] } }] },
          { choices: [{ delta: { content: '.' } }] },
          { choices: [{ delta: {}, logprobs: { content: [{ token: '.', logprob: 0, bytes: [46], top_logprobs: [] }] }, finish_reason: 'stop' }] },
        ]));
        if (body.model === 'judge') return route.fulfill(sse([
          { choices: [{ delta: { content: 'Answer.' }, finish_reason: 'length' }] },
          { choices: [], usage: { prompt_tokens: 128, prompt_tokens_details: { cached_tokens: 105 }, completion_tokens: 2, host_fallback: 'KV cache' } },
        ]));
        return route.fulfill(sse([{ choices: [{ delta: { content: 'Answer.' }, finish_reason: 'stop' }] }]));
      case '/v1/audio/transcriptions':
        await holdTranscript;
        return send({ text: 'Sample transcript.' });
      case '/v1/ocr': return send({
        text: 'Text on the sign', width: 1, height: 1, seconds: 0.1,
        lines: [{ text: 'Text on the sign', confidence: 1, box: [0, 0, 1, 0, 1, 1, 0, 1] }],
      });
      case '/v1/audio/speech':
        await holdAudio;
        if (!Array.isArray(body.input)) return send(file('clip1', 'audio/wav'));
        return send({ data: [1, 0].map((i) => ({ ...file('clip' + (i + 1), 'audio/wav'), index: i })) });
      case '/v1/cua/act':
        if (body.task === 'Error') return send({ status: 'error', failure_kind: 'timeout' });
        return send({
          model: body.model, status: 'ok', route: { accepted: 'fast', reason: 'fast_default' }, timing_ms: { server_total: 123.4 },
          plan: body.step ? { actions: [], terminal: 'finished', terminal_message: 'All done' } : {
            coordinate_protocol: 'normalized_0_1', actions: [
              { kind: 'click', point: [0.25, 0.5], end_point: null, keys: [], clear: false, repeat: 1 },
              { kind: 'type', text: '<a href="/bad">Example</a>' }, { kind: 'select', index: 0 },
            ],
          },
        });
      case '/v1/decide': return send({ model: body.model, usage: { prompt_tokens: 4 }, choice_index: 1, choice: 'B', options: ['A', 'B'], probabilities: [0.1, 0.9] });
      case '/v1/images/world': return send(file('world', body.response_format === 'viewer' ? 'text/html' : 'model/gltf-binary'));
      case '/v1/images/depth': return send({ seconds: 1, width: 1, height: 1, png: file('preview'), png16: file('preview16'), depth: file('depth', 'application/octet-stream') });
      case '/v1/images/segment': return send({ width: 1, height: 1, instances: [{ area: 1, score: 0.95, mask: file('mask') }] });
      case '/v1/images/generations':
      case '/v1/images/edits': {
        await holdImage;
        const edit = body instanceof FormData;
        const rows = Array.from({ length: Number(edit ? body.get('n') || 1 : body.n) }, (_, i) => ({
          loras: edit ? JSON.parse(body.get('loras')) : body.loras,
          type: 'image_generation.completed', image_index: i, seed: i + 5,
          ...(supported ? file((edit ? 'edit' : 'image') + i) : { b64_json: png.toString('base64') }),
        }));
        return route.fulfill(sse(rows.reverse()));
      }
      case '/v1/videos':
        if (body.get('callback_url')?.includes('private-rejected')) {
          return route.fulfill({ status: 400, json: { error: { message: 'Rejected ' + body.get('callback_url') } } });
        }
        videos.push(body);
        latestVideo = {
          callback_status: body.has('callback_url') ? 'delivered' : undefined,
          id: video, model: body.get('model'), prompt: body.get('prompt'), status: 'completed', progress: 100,
          seed_str: body.get('seed') || '18446744073709551615', seed: 18446744073709551615,
          requested_steps: 8, steps: 7, node: 'worker', seconds: '5', has_audio: false, variants: { video: true },
        };
        return send(latestVideo);
      case '/v1/tokenize':
        if (body.count_only) return send({ count: 128, max_model_len: 400 });
        if (body.prompt === 'Large') return send({
          tokens: Array.from({ length: 4321 }, (_, i) => i + 1),
          token_strs: Array(4321).fill('<img>'), count: 4321, max_model_len: 4096,
        });
        return send({ tokens: [1, 12], token_strs: ['Test', '.'], count: 2, max_model_len: 4096 });
      case '/v1/detokenize': return send({ content: 'Test.' });
      case '/v1/completions':
        if (body.stream) return route.fulfill(sse([
          { choices: [{ index: 0, text: 'Filled' }] },
          { choices: [{ index: 0, text: '', finish_reason: 'length' }] },
          { choices: [], usage: { prompt_tokens: 3, completion_tokens: 2, prompt_tokens_details: { cached_tokens: 1 } } },
        ]));
        return send({ choices: [{ index: 0, text: 'Filled', finish_reason: 'stop', logprobs: {
        tokens: ['Fill', 'ed'], token_logprobs: [0, -9999], text_offset: [0, 4], top_logprobs: [{ Fall: -10, Fill: 0 }, {}],
      } }], usage: { prompt_tokens: 4, completion_tokens: 2 } });
      default: errors.push('unexpected ' + pathname); return send({});
    }
  });
  const link = (name) => page.getByRole('link', { name, exact: true });
  const button = (name) => page.getByRole('button', { name, exact: true });
  const label = (name) => page.getByLabel(name, { exact: true });
  const select = (name, value) => (name.endsWith(' model') ? page.locator('aside select').first() : label(name)).selectOption(value);
  const go = async (group, name) => {
    if (!await link(name).count()) await link(group).click();
    if (name !== group) await link(name).click();
  };

  await page.goto(url + '?mode=files#key=user-key');
  await page.getByLabel('Media in this tab').selectOption('reference');
  await label('Choose files to upload').setInputFiles([
    { name: 'scene-' + 'x'.repeat(120) + '.png', mimeType: 'image/png', buffer: png },
    { name: 'voice.wav', mimeType: 'audio/wav', buffer: wav },
  ]);
  await button('Upload files').click();
  await page.getByText('file-2', { exact: true }).waitFor();
  assert.equal(uploads[0].bytes, png.length);
  assert.equal(uploads[1].content_type, 'audio/wav');
  await page.setViewportSize({ width: 360, height: 800 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  await page.setViewportSize({ width: 1280, height: 900 });
  await label('Find by file ID').fill('file-existing');
  await button('Find file').click();
  const existing = page.locator('article').filter({ hasText: 'file-existing' });
  await existing.getByText('Delete', { exact: true }).click();
  await button('Confirm delete').click();
  await existing.waitFor({ state: 'hidden' });
  assert.deepEqual(deleted, ['existing']);

  const openWith = async (id, destination) => {
    const row = page.locator('article').filter({ hasText: id });
    await row.getByRole('button', { name: 'Open with…' }).click();
    const choice = row.getByLabel('Tool and model');
    if (id === 'file-1') {
      assert.equal(await choice.locator('[value="speech:clone"], [value="first:magi-text"], [value="image:janus"]').count(), 0);
      assert.equal(await choice.locator('[value="control:control"], [value="first:ltx"], [value="references:h3"]').count(), 3);
    }
    await choice.selectOption(destination);
    await row.getByRole('button', { name: 'Open', exact: true }).click();
    await row.waitFor({ state: 'hidden' });
    assert.equal(page.url().includes(id), false);
    assert.equal(uploads.length, 2);
  };
  // A slow lazy module can outlive the navigation that requested it.
  let resume;
  const delayed = new Promise(resolve => { resume = resolve; });
  await page.route(/\/assets\/SpeechView-[^/]+\.js$/, async route => {
    await delayed;
    await route.continue();
  });
  await openWith('file-2', 'speech:clone');
  await page.getByText('Opening tool…').waitFor();
  await page.goBack();
  await button('Upload files').waitFor();
  assert.equal(new URL(page.url()).search, '?mode=files');
  assert.equal(new URL(page.url()).hash, '');
  assert.equal(await page.evaluate(() => history.state), null);
  resume();
  await page.goForward();
  assert.equal(new URL(page.url()).search, '?mode=speak');
  assert.equal(await page.evaluate(() => history.state), null);
  await button('Retry voices').click();
  await page.getByTestId('voice-picker').waitFor();
  await label('Voice reference').first().waitFor();
  assert.equal(await label('Reference transcript').count(), 0);
  await go('Tools', 'Files');
  await page.setViewportSize({ width: 360, height: 800 });
  await openWith('file-2', 'speech:clone');
  await label('Reference transcript').waitFor();
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  await page.setViewportSize({ width: 1280, height: 900 });
  await go('Tools', 'Files');
  await openWith('file-1', 'panorama:depth');
  await page.getByRole('heading', { name: 'Export a 3D panorama' }).waitFor();
  await button('Remove ' + uploads[0].filename).waitFor();
  await go('Tools', 'Files');
  await openWith('file-1', 'control:control');
  await button('Remove ' + uploads[0].filename).waitFor();
  await go('Tools', 'Files');
  await openWith('file-1', 'chat:janus');
  assert.equal(requests['/v1/chat/completions'], undefined);
  await page.getByText('Sampling and output').click();
  assert.equal(await page.getByLabel('Reply format').count(), 0);
  await label('Top-k').fill('7');
  await label('Message').fill('Describe.');
  await button('Send').click();
  await button('Stop').waitFor({ state: 'hidden' });
  const chat = requests['/v1/chat/completions'];
  await label('Message').fill('New text');
  assert.equal(await button('Count tokens').count(), 0, 'the history includes media');
  assert.equal(chat.model, 'janus');
  assert.equal(await label('Tokens per image').count(), 0);
  assert.deepEqual(chat.messages.at(-1).content[0], { type: 'image_url', file_id: 'file-1' });
  assert.equal(chat.top_k, 7);
  assert.equal(chat.tools, undefined);
  assert.equal(chat.response_format, undefined);
  await select('Chat model', 'bagel');
  await label('Let the model think first').check();
  await label('Message').fill('Describe.');
  await select('Attach temporary file', 'file-1');
  await button('Send').click();
  await button('Stop').waitFor({ state: 'hidden' });
  const bagel = requests['/v1/chat/completions'];
  assert.equal(bagel.tools, undefined);
  assert.equal(bagel.reasoning_effort, 'medium');
  assert.equal(bagel.model, 'bagel');
  await select('Chat model', 'small');
  assert.equal(await label('Let the model think first').count(), 0);
  await label('Message').fill('What do you hear?');
  await go('Tools', 'Files');
  await openWith('file-2', 'chat:small');
  assert.equal(await label('Message').inputValue(), 'What do you hear?');
  await button('Send').click();
  await button('Stop').waitFor({ state: 'hidden' });
  const question = requests['/v1/chat/completions'];
  assert.equal(question.model, 'small');
  assert.equal(question.tools, undefined);
  assert.equal(question.reasoning_effort, undefined);
  assert.deepEqual(question.messages.at(-1).content[0], { type: 'input_audio', file_id: 'file-2' });
  await label('Message').fill('Another question.');
  await button('Send').click();
  await button('Stop').waitFor({ state: 'hidden' });
  const followup = requests['/v1/chat/completions'].messages;
  assert.equal(followup.filter((m) => m.role === 'user').length, 2);
  assert.equal(followup.at(-3).content, 'What do you hear?');
  await label('Caption a recording').check();
  await select('Attach temporary file', 'file-2');
  await button('Send').click();
  await button('Stop').waitFor({ state: 'hidden' });
  const caption = requests['/v1/chat/completions'];
  assert.equal(caption.caption, true);
  assert.equal(caption.messages.length, 1);
  await select('Chat model', 'judge');
  await page.getByLabel('Reply format').selectOption('json_schema');
  await label('Message').fill('Classify.');
  await button('Count tokens').click();
  await page.getByText('128 prompt tokens of 400').waitFor();
  const { count_only, ...countBody } = requests['/v1/tokenize'];
  assert.equal(count_only, true);
  assert.equal(countBody.messages.at(-1).content, 'Classify.');
  await button('Limit reply to 272').click();
  assert.equal(await page.getByLabel('Longest reply').inputValue(), '272');
  await button('Send').click();
  await button('Stop').waitFor({ state: 'hidden' });
  assert.equal(requests['/v1/chat/completions'].response_format.type, 'json_schema');
  await page.getByText('105 of 128 prompt tokens cached').waitFor();
  await page.getByText('Token limit reached').waitFor();
  await page.getByText(/ran on the CPU.*KV cache/).waitFor();

  const original = requests['/v1/chat/completions'];
  assert.deepEqual(original, { ...countBody, max_tokens: 272, stream: true, stream_options: { include_usage: true, progress: true } });
  assert.equal(original.logprobs, undefined);
  assert.match(original.messages[0].content, /server may route requests/);
  assert.equal(await page.title(), 'oxinfer on ' + new URL(url).host);
  await label('Message').fill('Test context');
  await button('Count tokens').click();
  await page.getByText('128 prompt tokens of 400').waitFor();
  assert.equal(requests['/v1/tokenize'].messages.at(-2).content, 'Answer.');
  await label('Inspect token probabilities').check();
  await label('Top candidates per token').fill('2');
  await button('Edit').click();
  await label('Edit message').fill('Try another class.');
  await button('Send edit').click();
  await button('Show original').waitFor();
  const revised = requests['/v1/chat/completions'];
  assert.equal(revised.messages.at(-1).content, 'Try another class.');
  assert.equal(revised.logprobs, true);
  assert.equal(revised.top_logprobs, 2);
  await page.getByText('Token probabilities · 2').click();
  await page.getByText('25.00%').waitFor();
  assert.equal(await page.locator('.probabilities img').count(), 0);
  await button('Token 2 · . · 100.00%').click();
  await page.getByText(/Bytes 46/).waitFor();
  await label('Inspect token probabilities').uncheck();
  await button('Count tokens').click();
  await page.getByText('128 prompt tokens of 400').waitFor();
  assert.equal(requests['/v1/tokenize'].messages.at(-3).content, 'Try another class.');
  assert.equal(requests['/v1/tokenize'].messages.at(-2).logprobs, undefined);
  await button('Show original').click();
  assert.equal(await page.locator('.probabilities').count(), 0);
  assert.equal(await page.locator('.context-count').count(), 0);
  await button('Count tokens').click();
  await page.getByText('128 prompt tokens of 400').waitFor();
  assert.equal(requests['/v1/tokenize'].messages.at(-3).content, 'Classify.');

  // A transfer to a lazy view must not send a prompt or overwrite a draft.
  await label('Message').fill('Keep this');
  assert.equal(await page.locator('.context-count').count(), 0);
  await button('Use in speech').click();
  assert.equal(await label('Text to say').inputValue(), 'Answer.');
  assert.equal(requests['/v1/audio/speech'], undefined);
  await go('Tools', 'Files');
  await openWith('file-2', 'transcription:small');
  holdTranscript = new Promise(resolve => { finishTranscript = resolve; });
  await button('Transcribe').click();
  await link('Chat').click();
  const transcribing = page.locator('nav [title="processing a recording"]');
  await transcribing.waitFor();
  finishTranscript();
  await transcribing.waitFor({ state: 'hidden' });
  await go('Audio', 'Transcribe');
  await button('Use in chat').click();
  assert.equal(await label('Message').inputValue(), 'Keep this');
  await button('Append text').click();
  assert.equal(await label('Message').inputValue(), 'Keep this\n\nSample transcript.');
  await go('Tools', 'Files');
  await openWith('file-1', 'ocr:scan');
  await button('Read text').click();
  await button('Use in chat').click();
  await button('Keep draft').click();
  assert.equal(await label('Message').inputValue(), 'Keep this\n\nSample transcript.');
  await go('Tools', 'OCR');
  await button('Use in speech').click();
  await button('Replace draft').click();
  assert.equal(await label('Text to say').inputValue(), 'Text on the sign');
  assert.equal(requests['/v1/audio/speech'], undefined);
  assert.equal(requests['/v1/chat/completions'], revised);
  assert.ok(!page.url().includes('sign'));
  await link('Chat').click();
  await select('Attach temporary file', 'file-1');
  await label('Tokens per image').fill('65537');
  assert(await button('Send').isDisabled());
  await label('Tokens per image').fill('280');
  await button('Send').click();
  await button('Stop').waitFor({ state: 'hidden' });
  const visionTurn = requests['/v1/chat/completions'];
  assert.equal(visionTurn.max_soft_tokens, undefined);
  assert.equal(visionTurn.messages.at(-1).max_soft_tokens, 280);
  await button('Retry').click();
  await button('Stop').waitFor({ state: 'hidden' });
  assert.equal(requests['/v1/chat/completions'].messages.at(-1).max_soft_tokens, 280);
  await label('Message').fill('');

  await go('Create', 'Image');
  await select('Image model', 'janus');
  await label('Image description').fill('Lake');
  await label('Image count').fill('2');
  holdImage = new Promise(resolve => { finishImage = resolve; });
  await button('Generate').click();
  await link('Chat').click();
  const imageMark = page.locator('nav [title="generating an image"]');
  await imageMark.waitFor();
  finishImage();
  await imageMark.waitFor({ state: 'hidden' });
  await go('Create', 'Image');
  assert.equal(await label('Image description').inputValue(), 'Lake');
  await button('Image 2').click();
  assert.equal(requests['/v1/images/generations'].size, undefined);
  assert.equal(requests['/v1/images/generations'].file_mode, 'reference');
  assert.match(await link('Save as PNG').getAttribute('href'), /file-image1/);
  await select('Image model', 'control');
  await select('Reuse control image', 'file-1');
  await label('Control scale').fill('0.75');
  await label('Control end').fill('0.8');
  await select('Reuse control mask (optional)', 'file-image0');
  await button('Generate').click();
  await button('Image 2').waitFor({ state: 'hidden' });
  const controlled = requests['/v1/images/generations'];
  assert.equal(controlled.control_image, 'file-1');
  assert.equal(controlled.control_scale, 0.75);
  assert.equal(controlled.control_end, 0.8);
  assert.equal(controlled.mask, 'file-image0');
  await label('Image description').fill('unsent image prompt');
  await select('Recent results', '1');
  assert.equal(await label('Image description').inputValue(), 'unsent image prompt');
  assert.match(await link('Save as PNG').getAttribute('href'), /file-image1/);
  await page.getByText('Seed 6', { exact: true }).waitFor();
  await page.getByText('Original prompt', { exact: true }).click();
  await button('Reuse prompt').click();
  assert.equal(await label('Image description').inputValue(), 'Lake');
  await select('Compare with', '2');
  await label('Image comparison').fill('35');
  assert.match(await label('Image comparison').getAttribute('aria-valuetext'), /35% of result 2/);
  await button('Dismiss result').click();
  assert.equal(await label('Image comparison').count(), 0);
  assert.equal(await label('Recent results').count(), 0);
  assert.match(await link('Save as PNG').getAttribute('href'), /file-image0/);
  await select('Image model', 'flux');
  await select('Reuse control image', 'file-1');
  // A slow local image must not override a later selection or Clear.
  await page.evaluate(() => {
    const decode = window.createImageBitmap;
    window.createImageBitmap = (file, ...args) => file.name === 'slow.png'
      ? new Promise((resolve, reject) => { window.finishDecode = () => decode(file).then(resolve, reject); })
      : decode(file, ...args);
  });
  const slowInput = page.locator('label').filter({ hasText: /^Image\s*$/ }).locator('input[type=file]');
  const slowFile = { name: 'slow.png', mimeType: 'image/png', buffer: png };
  await slowInput.setInputFiles(slowFile);
  await page.getByText('Reading image…', { exact: true }).waitFor();
  assert.equal(await button('Generate').isEnabled(), false);
  await select('Reuse input image', 'file-image1');
  const thumb = page.getByAltText(/^Input image,/);
  await thumb.waitFor();
  await page.evaluate(() => window.finishDecode());
  assert.match(await thumb.getAttribute('src'), /file-image1/);
  await slowInput.setInputFiles(slowFile);
  await button('Clear the image').click();
  await page.evaluate(() => window.finishDecode());
  assert.equal(await thumb.count(), 0);
  await select('Reuse input image', 'file-image1');
  await button('Edit').click();
  await page.locator('.picture[src*="file-edit0"]').waitFor();
  const edit = requests['/v1/images/edits'];
  assert.deepEqual(edit.getAll('image'), ['file-image1']);
  assert.equal(edit.get('control_image'), 'file-1');
  assert.equal(edit.get('file_mode'), 'reference');

  await select('Image model', 'editor');
  await select('Reuse input image', 'file-image1');
  await select('Reuse additional images (multi-image models)', 'file-image0');
  await Promise.all([page.waitForResponse('**/v1/images/edits'), button('Edit').click()]);
  assert.deepEqual(requests['/v1/images/edits'].getAll('image'), ['file-image1', 'file-image0']);

  // LoRAs are advertised per model, including adapters on cluster workers.
  assert.equal(await label('Add LoRA').count(), 0);
  await select('Image model', 'sd');
  await button('Clear the image').click();
  await select('Add LoRA', 'light');
  await select('Add LoRA', 'ink');
  assert.equal(await label('Add LoRA').locator('option[value="ink"]').count(), 0);
  await label('ink scale').fill('4.1');
  assert.ok(await button('Generate').isDisabled());
  await label('ink scale').fill('-0.25');
  await page.getByText('Pipeline settings', { exact: true }).click();
  await page.getByLabel('Options for').selectOption('Stable Diffusion');
  await page.getByText('SDXL framing', { exact: true }).click();
  await label('Original size (height, width)').fill('768, 1024');
  await label('Crop (top, left)').fill('0,10');
  await page.getByText('Negative prompt framing', { exact: true }).click();
  await label('Negative target size (height, width)').fill('384,512');
  await label('Image count').fill('2');
  await button('Generate').click();
  await button('Image 2').click();
  const batch = page.getByRole('group', { name: 'Image batch' });
  assert.equal(await batch.locator('img').count(), 2);
  assert.equal(await button('Image 2').getAttribute('aria-pressed'), 'true');
  const sibling = await label('Compare with').locator('option').last().getAttribute('value');
  assert.match(sibling, /^[0-9]+\.1$/);
  await select('Compare with', sibling);
  await label('Image comparison').fill('70');
  assert.match(await label('Image comparison').getAttribute('aria-valuetext'), /70% of result \d+\.1, 30% of result \d+\.2/);
  await button('Image 1').click();
  assert.equal(await label('Image comparison').count(), 0);
  await button('Image 2').click();
  const mix = [{ id: 'light', scale: 1 }, { id: 'ink', scale: -0.25 }];
  assert.deepEqual(requests['/v1/images/generations'].loras, mix);
  assert.deepEqual(requests['/v1/images/generations'].original_size, [768, 1024]);
  assert.deepEqual(requests['/v1/images/generations'].negative_target_size, [384, 512]);
  await page.getByText('LoRA ink × -0.25', { exact: true }).waitFor();
  await button('Clear LoRAs').click();
  const firstBatch = requests['/v1/images/generations'];
  await Promise.all([page.waitForResponse('**/v1/images/generations'), button('Run batch again').click()]);
  assert.deepEqual(requests['/v1/images/generations'], firstBatch);
  await button('Reuse LoRAs').click();
  assert.equal(await label('ink scale').inputValue(), '-0.25');
  await button('Remove light').click();
  await label('ink scale').fill('0');
  await button('Use as input').click();
  await label('Image count').fill('1');
  await Promise.all([page.waitForResponse('**/v1/images/edits'), button('Edit').click()]);
  assert.deepEqual(JSON.parse(requests['/v1/images/edits'].get('loras')), [{ id: 'ink', scale: 0 }]);
  assert.equal(requests['/v1/images/edits'].get('crops_coords_top_left'), '0,10');
  await page.getByText('LoRA ink × 0', { exact: true }).waitFor();
  await button('Keep only this result').click();
  assert.equal(await label('Recent results').count(), 0);
  for (const id of sd.lora_ids.slice(1, 8)) await select('Add LoRA', id);
  assert.ok(await label('Add LoRA').isDisabled());
  await button('Clear LoRAs').click();
  await button('Reset framing').click();
  await Promise.all([page.waitForResponse('**/v1/images/edits'), button('Edit').click()]);
  assert.ok(!requests['/v1/images/edits'].has('loras'));
  assert.ok(!requests['/v1/images/edits'].has('original_size'));
  assert.ok(!requests['/v1/images/edits'].has('negative_target_size'));
  await select('Add LoRA', 'light');
  await select('Image model', 'janus');
  assert.equal(await label('Add LoRA').count(), 0);
  assert.equal(await page.getByText('SDXL framing', { exact: true }).count(), 0);
  await Promise.all([page.waitForResponse('**/v1/images/generations'), button('Generate').click()]);
  assert.equal(requests['/v1/images/generations'].loras, undefined);

  await go('Audio', 'Speak');
  // A previous Files handoff and the voice input survive navigation.
  await label('Reference transcript').fill('Hello.');
  await page.getByLabel('Generate one clip per line').check();
  await label('Text to say').fill('First\nSecond');
  holdAudio = new Promise(resolve => { finishAudio = resolve; });
  await button('Speak').click();
  await link('Chat').click();
  const audioMark = page.locator('nav [title="generating audio"]');
  await audioMark.waitFor();
  finishAudio();
  await audioMark.waitFor({ state: 'hidden' });
  await go('Audio', 'Speak');
  await page.locator('.clips audio').nth(1).waitFor();
  assert.equal(await page.locator('.clips audio[autoplay]').count(), 0);
  const speech = requests['/v1/audio/speech'];
  assert.deepEqual(speech.input, ['First', 'Second']);
  assert.equal(speech.voice_reference_text, 'Hello.');
  assert.equal(speech.voice_reference, 'file-2');
  assert.equal(speech.voice, undefined);
  assert.match(await page.locator('.clips audio').first().getAttribute('src'), /file-clip1/);
  await select('Reuse voice reference', 'file-clip1');
  await page.getByLabel('Reference transcript 2').fill('First.');
  await Promise.all([page.waitForResponse('**/v1/audio/speech'), button('Speak').click()]);
  assert.deepEqual(requests['/v1/audio/speech'].voice_reference, ['file-2', 'file-clip1']);
  assert.deepEqual(requests['/v1/audio/speech'].voice_reference_text, ['Hello.', 'First.']);
  await select('Text-to-speech model', 'small');
  await label('Voice instructions').fill('Speak softly.');
  await select('Reuse voice reference', 'file-2');
  await label('Text to say').fill('A quiet voice.');
  await Promise.all([page.waitForResponse('**/v1/audio/speech'), button('Speak').click()]);
  assert.equal(requests['/v1/audio/speech'].instructions, 'Speak softly.');
  assert.equal(requests['/v1/audio/speech'].voice_reference, 'file-2');
  assert.equal(requests['/v1/audio/speech'].voice_reference_text, undefined);
  await page.getByRole('combobox', { name: 'Generate', exact: true }).selectOption({ label: 'Sound from a description' });
  await label('Sound description').fill('A doorbell chimes twice.');
  await Promise.all([page.waitForResponse('**/v1/audio/speech'), button('Generate sound').click()]);
  assert.equal(requests['/v1/audio/speech'].generate, true);
  assert.equal(requests['/v1/audio/speech'].voice_reference, undefined);
  assert.equal(requests['/v1/audio/speech'].instructions, undefined);
  const openResult = async (result, destination) => {
    await result.getByRole('button', { name: 'Open with…' }).click();
    const dialog = page.getByRole('dialog', { name: 'Open with' });
    await dialog.getByLabel('Tool and model').selectOption(destination);
    await dialog.getByRole('button', { name: 'Open', exact: true }).click();
    await dialog.waitFor({ state: 'hidden' });
  };
  await openResult(page.locator('.clips .clip').first(), 'voice:haru');
  assert.equal(uploads.length, 2);
  await select('Reuse voice reference', 'file-2');
  await label('End after silence (s)').fill('1.5');
  await label('Longest answer (s)').fill('20');
  await label('Top-p').fill('1.1');
  assert(await button('Send').isDisabled());
  await label('Top-p').fill('0.8');
  await label('Top-k').fill('12');
  await label('Temperature').fill('0');
  await button('Send').click();
  await page.getByText('Welcome!', { exact: true }).waitFor();
  const voice = requests['/v1/chat/completions'];
  assert.equal(voice.audio.voice_reference, 'file-2');
  assert.equal(voice.messages.at(-1).content[0].file_id, 'file-clip1');
  assert.equal(voice.file_mode, 'reference');
  assert.equal(voice.max_reply_seconds, 20);
  assert.equal(voice.end_silence_seconds, 1.5);
  assert.equal(voice.temperature, 0);
  assert.equal(voice.top_p, .8);
  assert.equal(voice.top_k, 12);
  assert.equal(voice.max_tokens, undefined);
  assert.equal(await label('Images').count(), 0);
  await go('Tools', 'Files');
  await openWith('file-1', 'voice-image:omni');
  await label('Tokens per image').fill('140');
  await select('Reuse recording', 'file-2');
  await label('Max reply slots').fill('123');
  await label('Text').fill('Use both inputs.');
  await button('Send').click();
  await page.getByText('Welcome!', { exact: true }).waitFor();
  const spoken = requests['/v1/chat/completions'];
  assert.equal(spoken.model, 'omni');
  assert.equal(spoken.max_tokens, 123);
  assert.equal(spoken.max_reply_seconds, undefined);
  assert.deepEqual(spoken.messages.at(-1), { role: 'user', max_soft_tokens: 140, content: [
    { type: 'image_url', file_id: 'file-1' }, { type: 'input_audio', file_id: 'file-2' }, { type: 'text', text: 'Use both inputs.' },
  ] });
  assert.equal(uploads.length, 2);
  await openResult(page.locator('.turns .turn').first(), 'transcription:small');
  await page.locator('audio[src*="file-reply"]').waitFor();
  assert.equal(uploads.length, 2);

  await go('Tools', 'Decisions');
  await select('Use temporary file', 'file-1');
  await label('Options, one per line').fill(Array.from({ length: 18 }, (_, i) => 'Option ' + i).join('\n'));
  await page.getByLabel('Strategy for more than').selectOption('tournament');
  await label('Tokens per image').fill('140');
  await button('Run decisions').click();
  await page.getByText('90% confidence', { exact: false }).waitFor();
  assert.equal(requests['/v1/decide'].state[0].image, 'file-1');
  assert.equal(requests['/v1/decide'].strategy, 'tournament');
  assert.equal(requests['/v1/decide'].attachments.max_soft_tokens, 140);
  await go('Tools', 'Computer use');
  await select('Reuse screenshot', 'file-1');
  await label('Task').fill('Open the menu');
  await page.getByRole('combobox', { name: 'Domain' }).selectOption('browser');
  await page.getByRole('combobox', { name: 'Inference mode' }).selectOption('skycua_fast');
  await label('Max new tokens').fill('128');
  await button('Propose actions').click();
  const actions = label('Proposed actions');
  await actions.waitFor();
  const first = requests['/v1/cua/act'];
  assert.equal(first.model, 'sky');
  assert.equal(first.image, 'file-1');
  assert.equal(first.domain, 'browser');
  assert.equal(first.mode, 'skycua_fast');
  assert.equal(first.max_new_tokens, 128);
  assert.equal(first.history, undefined);
  assert.match(first.episode_id, /^[a-f0-9]{32}$/);
  assert.match(await actions.innerText(), /<a href=/);
  assert.doesNotMatch(await actions.innerText(), /null|false|keys|repeat/);
  assert.match(await actions.innerText(), /index 0/);
  assert.equal(await actions.locator('a').count(), 0);
  assert.equal(await page.locator('figure circle').getAttribute('cx'), '25%');
  await label('Show action markers').uncheck();
  assert.equal(await page.locator('figure circle').count(), 0);
  await label('Feedback (optional)').fill('It opened');
  await button('Record completed step').click();
  assert.equal(await button('Propose actions').isDisabled(), true);
  await select('Reuse screenshot', 'file-image0');
  await button('Propose actions').click();
  await page.getByText('finished All done', { exact: true }).waitFor();
  const second = requests['/v1/cua/act'];
  assert.equal(second.image, 'file-image0');
  assert.equal(second.episode_id, first.episode_id);
  assert.notEqual(second.request_id, first.request_id);
  assert.equal(second.step, 1);
  assert.deepEqual(second.history_frames, ['file-1']);
  assert.equal(second.history[0].accepted_route, 'fast');
  assert.equal(second.history[0].feedback, 'It opened');
  assert.equal(second.history[0].plan.actions[1].kind, 'type');
  assert.equal(await button('Record completed step').count(), 0);
  await button('Clear history').click();
  await label('Task').fill('Error');
  await button('Propose actions').click();
  await page.getByRole('alert').filter({ hasText: 'timeout' }).waitFor();
  assert.equal(requests['/v1/cua/act'].history, undefined);
  assert.notEqual(requests['/v1/cua/act'].episode_id, first.episode_id);
  await go('Tools', 'Depth');
  await select('Use temporary file', 'file-1');
  await label('Include per-pixel distances').check();
  await button('Estimate depth').click();
  const preview = page.getByAltText('Depth preview');
  await preview.waitFor();
  assert.equal(downloads.includes('depth'), false);
  await preview.evaluate((img) => img.dispatchEvent(new MouseEvent('click', {
    clientX: Math.ceil(img.getBoundingClientRect().x), clientY: Math.ceil(img.getBoundingClientRect().y),
  })));
  await page.getByText('1.000 m', { exact: false }).waitFor();
  assert.equal(requests['/v1/images/depth'].get('file'), 'file-1');
  await button('3D panorama').click();
  await select('Reuse panorama', 'file-1');
  await button('Build GLB mesh').click();
  await page.locator('[download="world.glb"]').waitFor();
  assert.equal(requests['/v1/images/world'].model, 'depth');
  assert.equal(requests['/v1/images/world'].image, 'file-1');
  assert.equal(requests['/v1/images/world'].file_mode, 'reference');
  await select('Reuse radial depth map (optional)', 'file-depth');
  await page.getByLabel('Export format').selectOption('viewer');
  await page.getByText('Layers and mesh').click();
  await select('Reuse foreground masks', 'file-image1');
  await select('Reuse sky mask', 'file-image0');
  await button('Build Offline HTML viewer').click();
  await page.locator('[download="world.html"]').waitFor();
  const world = requests['/v1/images/world'];
  assert.equal(world.depth_map, 'file-depth');
  assert.equal(world.model, undefined);
  assert.equal(world.sky_mask, 'file-image0');
  assert.deepEqual(world.foreground_masks, ['file-image1']);
  assert.equal(world.mesh_stride, 2);
  assert.equal(world.backdrop, true);
  assert(!downloads.includes('world'), 'the page must not load generated HTML');
  await go('Tools', 'Segment');
  await select('Use temporary file', 'file-1');
  await label('Objects to find').fill('spot');
  await button('Find objects').click();
  await page.locator('canvas').waitFor();
  assert.equal(requests['/v1/images/segment'].get('image'), 'file-1');
  assert.equal(requests['/v1/images/segment'].get('file_mode'), 'reference');
  const earlierEdit = requests['/v1/images/edits'];
  await button('Clear selection').click();
  assert(await button('Edit selection').isDisabled());
  await button('Select all').click();
  await page.getByRole('combobox', { name: 'Inpainting model' }).selectOption('sd');
  await button('Edit selection').click();
  await page.locator('img[alt="Mask"][src*="file-mask"]').waitFor();
  await page.locator('img[alt^="Input image"][src*="file-1"]').waitFor();
  assert.equal(requests['/v1/images/edits'], earlierEdit);
  await label('Image description').fill('Change only the selected area');
  await Promise.all([page.waitForResponse('**/v1/images/edits'), button('Edit').click()]);
  assert.equal(requests['/v1/images/edits'].get('image'), 'file-1');
  assert.equal(requests['/v1/images/edits'].get('mask'), 'file-mask');
  assert.equal(uploads.length, 2);
  await go('Tools', 'Segment');
  await select('Use temporary file', 'file-1');
  await label('Objects to find').fill('spot');
  await button('Find objects').click();
  await page.getByRole('combobox', { name: 'Inpainting model' }).selectOption('sd');
  await button('Edit background').click();
  const background = page.locator('img[alt="Mask"][src^="blob:"]');
  await background.waitFor();
  const pixel = await background.evaluate(async image => {
    await image.decode();
    const ctx = document.createElement('canvas').getContext('2d');
    ctx.drawImage(image, 0, 0);
    return Array.from(ctx.getImageData(0, 0, 1, 1).data);
  });
  assert.deepEqual(pixel, [0, 0, 0, 255], 'the selected white pixel is protected in the background mask');
  assert.equal(uploads.length, 2);

  await go('Create', 'Video');
  await label('Prompt').fill('A boat');
  await select('Reuse soundtrack', 'file-2');
  const notify = label('Notify a service when this job ends');
  const callback = label('Callback URL (optional)');
  await notify.check();
  await callback.fill('http://example.org/hook');
  assert(await button('Generate video').isDisabled());
  await callback.fill('https://user:pw@example.org/hook');
  assert(await button('Generate video').isDisabled());
  const hook = 'https://example.org/video?job=private-test';
  await callback.fill('https://example.org/private-rejected');
  await button('Generate video').click();
  await page.getByText(/Check the callback URL/).waitFor();
  assert.equal(await page.getByText(/private-rejected/).count(), 0);
  await notify.check();
  await page.setViewportSize({ width: 340, height: 800 });
  assert.equal(await page.evaluate(() => document.body.scrollWidth - innerWidth), 0);
  await callback.fill(hook);
  await button('Generate video').click();
  await page.getByTestId('video-player').waitFor();
  assert.equal(videos[0].get('audio_input'), 'file-2');
  await page.getByText('Notification delivered', { exact: true }).waitFor();
  assert.equal(videos[0].get('callback_url'), hook);
  assert.equal(await callback.count(), 0);
  assert.equal(await notify.isChecked(), false);
  await page.setViewportSize({ width: 1280, height: 800 });
  await notify.check();
  assert.equal(await callback.inputValue(), '');
  assert(!await page.evaluate(() => JSON.stringify([localStorage, sessionStorage, history.state, location.href, document.body.innerText]).includes('private-test')));
  await callback.fill(hook);
  await page.getByText(/ltx on worker/).waitFor();
  await button('Reuse seed').click();
  assert.equal(await label('Seed').inputValue(), '18446744073709551615');
  await label('Seed').fill('18446744073709551616');
  assert(await button('Generate video').isDisabled());
  await label('Seed').fill('1234');
  await label('Prompt').fill('New draft');
  await go('Tools', 'Files');
  await go('Create', 'Video');
  assert.equal(await label('Prompt').inputValue(), 'New draft');
  assert.equal(await notify.isChecked(), false);
  await Promise.all([page.waitForRequest('**/v1/videos'), button('Run again').click()]);
  await button('Generate video').waitFor();
  const replay = videos.pop();
  assert.equal(replay.get('seed'), '18446744073709551615');
  assert.equal(replay.get('audio_input'), 'file-2');
  assert.equal(replay.get('prompt'), 'A boat');
  assert.equal(replay.has('callback_url'), false);
  assert.equal(replay.has('steps'), false);
  assert.equal(await label('Seed').inputValue(), '1234');
  await button('Delete').click();
  await button('Keep').click();
  const previousTranscript = requests['/v1/audio/transcriptions'];
  await openResult(page.locator('.player-box'), 'transcription:small');
  await page.locator('audio[src*="file-movie"]').waitFor();
  assert.equal(requests['/v1/audio/transcriptions'], previousTranscript);
  assert(!page.url().includes('file-movie'));
  await go('Create', 'Video');
  await label('Seed').fill('');
  await notify.check();
  await callback.fill(hook);
  await select('Video model', 'h3');
  assert.equal(await notify.isChecked(), false);
  await page.getByText('Frames and motion guidance').click();
  await label('Frame count').fill('124');
  await label('Motion scale').fill('1.25');
  await select('Reuse references (ref2va)', 'file-1');
  await Promise.all([page.waitForRequest('**/v1/videos'), button('Generate video').click()]);
  await button('Generate video').waitFor();
  assert.equal(videos[1].get('motion_scale'), '1.25');
  assert.equal(videos[1].has('callback_url'), false);
  assert.equal(videos[1].get('frames'), '124');
  assert.equal(videos[1].has('seconds'), false);
  assert.equal(videos[1].get('references[]'), 'file-1');
  await select('Video model', 'magi2-preview');
  await select('Reuse reference images', 'file-1');
  await label('Refinement size (optional)').fill('1920x1088');
  await notify.check();
  await callback.fill('  ');
  await Promise.all([page.waitForRequest('**/v1/videos'), button('Generate video').click()]);
  await button('Generate video').waitFor();
  assert.equal(videos[2].get('seconds'), '10');
  assert.equal(videos[2].has('callback_url'), false);
  assert.equal(videos[2].get('refine'), '1920x1088');
  assert.equal(videos[2].has('first_frame'), false);
  await select('Video model', 'magi-text');
  assert.equal(await label('First frame').count(), 0);
  assert.equal(await label('Reference images').count(), 0);
  assert.equal(uploads.length, 2, 'reused inputs should never trigger additional uploads');

  await go('Tools', 'Text tools');
  await label('Prompt').fill('Test.');
  await label('Apply chat template').check();
  await button('Tokenize').click();
  await button('Decode these IDs').click();
  assert.equal(requests['/v1/tokenize'].messages[0].content, 'Test.');
  await button('Detokenize').click();
  await page.getByText('Test.', { exact: true }).waitFor();
  assert.deepEqual(requests['/v1/detokenize'].tokens, [1, 12]);
  await page.getByLabel('Action').selectOption('completions');
  await label('Suffix (optional)').fill('after');
  await label('Top log probabilities').fill('2');
  await button('Complete').click();
  await page.getByText('Filled', { exact: true }).waitFor();
  assert.equal(requests['/v1/completions'].suffix, 'after');
  assert.equal(requests['/v1/completions'].logprobs, 2);
  await page.getByText('Token probabilities · 2').click();
  assert.equal(await page.locator('.probabilities tbody tr').first().textContent(), '"Fill"100.00%');
  await button('Token 2 · ed · 0%').click();
  await page.getByText(/Character offset 4/).waitFor();
  await page.getByLabel('Action').selectOption('tokenize');
  await label('Apply chat template').uncheck();
  await label('Prompt').fill('Large');
  await label('Count only').check();
  await button('Tokenize').click();
  await page.getByText(/272 remaining/).waitFor();
  assert.equal(requests['/v1/tokenize'].count_only, true);
  assert.equal(requests['/v1/tokenize'].return_token_strs, undefined);
  assert.equal(await button('Decode these IDs').count(), 0);
  await label('Count only').uncheck();
  await button('Tokenize').click();
  await page.getByText(/225 over limit/).waitFor();
  const list = page.getByRole('region', { name: 'Token list' });
  assert.equal(await list.locator('tbody tr').count(), 24);
  assert.equal(await list.locator('img').count(), 0);
  await list.getByText(/Choose a token range/).click();
  await label('First token').fill('4320');
  await label('Last token').fill('4319');
  assert(await button('Complete these IDs').isDisabled());
  await label('Last token').fill('4321');
  await button('Go to selection').click();
  assert.equal(await list.locator('tbody tr:not(.outside)').count(), 1);
  await list.getByRole('button', { name: 'Next' }).click();
  assert.equal(await list.locator('tbody tr').count(), 1);
  const [tokens] = await Promise.all([page.waitForEvent('download'), button('Save all tokens JSON').click()]);
  assert.equal(tokens.suggestedFilename(), 'tokens.json');
  await button('Complete these IDs').click();
  assert.equal(await label('Token IDs').inputValue(), '4320, 4321');
  await button('Complete').click();
  await page.getByText('Filled', { exact: true }).waitFor();
  assert.deepEqual(requests['/v1/completions'].prompt, [4320, 4321]);
  assert.equal(requests['/v1/completions'].suffix, undefined, 'do not reapply the tokenized suffix');
  const streaming = label('Show text while generating');
  await streaming.check();
  await button('Complete').click();
  await page.getByText('Completion 1 · length').waitFor();
  await page.getByText(/3 prompt tokens.*2 generated.*1 cached/s).waitFor();
  assert.equal(requests['/v1/completions'].stream, true);
  assert.deepEqual(requests['/v1/completions'].stream_options, { include_usage: true, progress: true });
  await label('Choices per prompt').fill('2');
  assert(await streaming.isDisabled());
  await label('Choices per prompt').fill('1');
  await label('One prompt per line (up to 32)').check();
  assert(await streaming.isDisabled());
  await label('Token IDs').fill('1 2\n[3, 4294967296]');
  await button('Complete').click();
  await page.getByText(/Enter nonnegative integer IDs/).waitFor();
  await label('Token IDs').fill('1 2\n[3, 4294967295]');
  await label('Suffix (optional)').fill('after ids');
  await button('Complete').click();
  await page.getByText('Filled', { exact: true }).waitFor();
  assert.deepEqual(requests['/v1/completions'].prompt, [[1, 2], [3, 4294967295]]);
  assert.equal(requests['/v1/completions'].suffix, 'after ids');
  assert.equal(requests['/v1/completions'].stream, undefined);
  assert.deepEqual(errors, []);
  const storage = await page.evaluate(() => JSON.stringify({ localStorage, sessionStorage }));
  assert.doesNotMatch(storage, /signature=|file-clip/);
  login = true;
  await go('Tools', 'Connect apps');
  page.once('dialog', d => d.accept());
  await button('Forget API key and reload').click();
  await label('API key').waitFor();
  const storedKey = () => page.evaluate(() => localStorage.getItem('oxinfer-api-key'));
  assert.equal(await storedKey(), null);
  await label('API key').fill('incorrect');
  await button('Continue').click();
  await page.getByRole('alert').filter({ hasText: 'rejected' }).waitFor();
  assert.equal(await storedKey(), null);
  await label('Remember key in this browser').uncheck();
  await label('API key').fill('user-key');
  await button('Continue').click();
  await link('Chat').waitFor();
  assert.equal(await storedKey(), null);
  await page.reload();
  await label('API key').fill('user-key');
  await button('Continue').click();
  await go('Tools', 'Files');
  await label('Choose files to upload').waitFor();
  assert.equal(await storedKey(), 'user-key');
  supported = false;
  await page.goto(url + '?mode=files');
  await label('Message').waitFor();
  await go('Tools', 'Text tools');
  assert.equal(await link('Files').count(), 0);
  await go('Tools', 'Computer use');
  await label('Screenshot').setInputFiles({ name: 'screen.png', mimeType: 'image/png', buffer: png });
  await label('Task').fill('Open the menu');
  await button('Propose actions').click();
  await actions.waitFor();
  const inline = requests['/v1/cua/act'];
  assert.equal(inline.image, 'data:image/png;base64,' + png.toString('base64'));
  assert.equal(inline.domain, 'desktop');
  assert.equal(inline.mode, 'skycua_dual');
  assert.equal(inline.max_new_tokens, undefined);
  await go('Create', 'Image');
  await select('Image model', 'janus');
  await label('Image description').fill('Lake');
  await button('Generate').click();
  await link('Save as PNG').waitFor();
  await page.setViewportSize({ width: 320, height: 800 });
  await button('Open with…').click();
  const picker = page.getByRole('dialog', { name: 'Open with' });
  await picker.getByLabel('Tool and model').selectOption('computer-use:sky');
  assert.equal(await picker.evaluate(e => e.scrollWidth - e.clientWidth), 0);
  await page.keyboard.press('Escape');
  await picker.waitFor({ state: 'hidden' });
  await openResult(page.locator('main'), 'computer-use:sky');
  assert.equal(requests['/v1/cua/act'], inline);
  await label('Task').fill('Read the screen');
  await Promise.all([page.waitForResponse('**/v1/cua/act'), button('Propose actions').click()]);
  assert.equal(requests['/v1/cua/act'].image, inline.image);
  assert.equal(uploads.length, 2);
  await actions.waitFor();
  assert.equal(await page.locator('.pane').evaluate((e) => e.scrollWidth - e.clientWidth), 0);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  assert.deepEqual(errors, []);
}

async function main() {
  const { preview } = await import('vite');
  const vite = await preview({
    root: path.resolve(__dirname, '..'), mode: 'native', base: '/', preview: { host: '127.0.0.1', port: 0 },
  });
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
    const page = await browser.newPage({ locale: 'en-US' });
    await smoke(page, vite.resolvedUrls.local[0]);
    console.log('Native bundle checks passed for uploads, signed media, chat, decisions, computer use, images, video, speech, depth, 3D panoramas and text tools.');
  } finally {
    await browser?.close();
    await vite.close();
  }
}
main().catch((e) => { console.error(e); process.exitCode = 1; });
