import assert from 'node:assert/strict';
import { wavInfo, wavSection } from '../src/lib/wav.js';
import { estimateSeparation } from '../src/lib/separation.js';
import { intervalsPath, probabilityPath, readRegions, regionDefaults, regionExport, regionSettings } from '../src/lib/speechRegions.js';
import { TemporaryFiles } from '../src/lib/files.js';

function fixture({ channels = 2, bits = 16, format = 1, extensible = false } = {}) {
  const rate = 8000;
  const stride = channels * bits / 8;
  const samples = Buffer.alloc(rate * stride);
  for (let i = 0; i < samples.length; i++) samples[i] = i % 256;
  const fmt = Buffer.alloc(extensible ? 48 : 24);
  fmt.write('fmt ');
  fmt.writeUInt32LE(fmt.length - 8, 4);
  fmt.writeUInt16LE(extensible ? 0xfffe : format, 8);
  fmt.writeUInt16LE(channels, 10);
  fmt.writeUInt32LE(rate, 12);
  fmt.writeUInt32LE(rate * stride, 16);
  fmt.writeUInt16LE(stride, 20);
  fmt.writeUInt16LE(bits, 22);
  if (extensible) {
    fmt.writeUInt16LE(22, 24);
    fmt.writeUInt16LE(bits, 26);
    fmt.writeUInt16LE(format, 32);
  }
  // A non-audio chunk with a pad byte must stay outside a selection.
  const junk = Buffer.alloc(14);
  junk.write('JUNK');
  junk.writeUInt32LE(5, 4);
  junk.write('notes', 8);
  const data = Buffer.alloc(8);
  data.write('data');
  data.writeUInt32LE(samples.length, 4);
  const header = Buffer.alloc(12);
  header.write('RIFF');
  header.writeUInt32LE(4 + fmt.length + junk.length + data.length + samples.length, 4);
  header.write('WAVE', 8);
  return { samples, file: new File([header, fmt, junk, data, samples], 'song.wav') };
}

for (const settings of [{ channels: 1, bits: 8 }, {}, { bits: 24 }, { bits: 32, format: 3, extensible: true }, { bits: 64, format: 3 }]) {
  const { samples, file } = fixture(settings);
  const info = await wavInfo(file);
  assert.equal(info.duration, 1);
  const result = wavSection(file, info, .125, 4001 / 8000);
  assert.equal(result.duration, 3001 / 8000);
  const section = await wavInfo(result.file);
  assert.equal(section.frames, 3001);
  assert.deepEqual(section.chunk, info.chunk);
  const bytes = Buffer.from(await result.file.arrayBuffer());
  assert.ok(!bytes.includes(Buffer.from('notes')));
  assert.equal(bytes.length % 2, 0);
  assert.equal(bytes.readUInt32LE(4), bytes.length - 8);
  assert.deepEqual(bytes.subarray(section.offset, section.offset + 3001 * info.stride), samples.subarray(1000 * info.stride, 4001 * info.stride));
  assert.equal(wavSection(file, info, .5, '').duration, .5);
  for (const [start, end] of [[-1, 0], [1, 0], [0, 0], [0, 2], ['oops', .5]]) {
    assert.throws(() => wavSection(file, info, start, end));
  }
}
assert.equal(await wavInfo(fixture({ format: 2 }).file), null);
assert.equal(await wavInfo(fixture().file.slice(0, 200)), null);
assert.equal(await wavInfo({ file_id: 'file-recording' }), null);
const options = { split: true, overlap: .25, shifts: 0 };
assert.deepEqual(estimateSeparation(60, 4, options), { bytes: 84672232, passes: 11, tooLong: false });
assert.equal(estimateSeparation(60, 4, { ...options, pcm16: true, shifts: 2 }, { source: 'htdemucs_ft' }).passes, 88);
assert.ok(estimateSeparation(7.7, 2, { ...options, split: false, shifts: 1 }).tooLong);
assert.ok(estimateSeparation(200, 6, options).bytes > 256 << 20);
assert.ok(estimateSeparation(200, 6, { ...options, pcm16: true }).bytes < 256 << 20);
assert.ok(estimateSeparation(200, 2, { ...options, segment: .25, overlap: .9 }).passes > 4096);
const files = new TemporaryFiles({ base: new URL('http://localhost/') });
const invalid = { file_id: 'file-away', download_url: 'http://example.org/content?signature=once' };
const regions = readRegions({ segments: [
  { start: 0, end: .1, ...invalid },
  { start: .2, end: .3, ...invalid, status: 'unavailable' },
  { start: .3, end: .5, b64_json: Buffer.from('wav').toString('base64') },
], duration: .5, probabilities_file: invalid }, files);
assert.match(regions.rows[0].error, /belong to this server/);
assert.match(regions.rows[1].error, /expired/);
assert.equal(await regions.rows[2].file.text(), 'wav');
assert.equal(files.items.length, 0);
assert.match(regions.seriesError, /belong to this server/);
assert.doesNotMatch(await regionExport(regions, 'json').text(), /signature|file-|b64_json|download_url/);
assert.match(readRegions({ segments: [], duration: 3, probabilities: [2] }, files).seriesError, /Invalid/);
assert.throws(() => readRegions({ segments: [], duration: 3, offset: '-2' }, files));
assert.throws(() => readRegions({ segments: [{ start: 1, end: 0 }], duration: 3 }, files));
assert.equal(intervalsPath([], 3), '');
assert.equal(intervalsPath([{ start: 0, end: 1 }], 3, true), 'M0 64H320V76H0Z');
const series = Array(90000).fill(0);
series[125] = 1;
const chart = probabilityPath(series, 3600, .04);
assert.equal(chart.split('H').length, 961);
assert.match(chart, /V0H/);
assert.ok(regionSettings({ ...regionDefaults, mode: 'chunks', merge_gap: 1, max_duration: 1.5 }).options);
assert.ok(regionSettings({ ...regionDefaults, mode: 'chunks', merge_gap: 1, max_duration: 1.49 }).error);
console.log('WAV section alignment, sample formats, Demucs estimates, speech clips, timeline and exports passed.');
