import assert from 'node:assert/strict';
import { subtitles, timeLabel } from '../src/lib/timings.js';

assert.equal(timeLabel(59.9999), '01:00.000');
assert.equal(timeLabel(3600.014), '01:00:00.014');
const segments = [
  { text: '   ', start: -30, end: 0 },
  { text: ' A & B\n\n--> <b> ', start: -1, end: 0 },
  { text: '次', start: 3661.1, end: 3661.501 },
];
assert.equal(subtitles(segments, false), '1\n00:00:00,000 --> 00:00:00,001\nA &amp; B --&gt; &lt;b&gt;\n\n2\n01:01:01,100 --> 01:01:01,501\n次\n');
assert.equal(subtitles(segments, true), 'WEBVTT\n\n00:00:00.000 --> 00:00:00.001\nA &amp; B --&gt; &lt;b&gt;\n\n01:01:01.100 --> 01:01:01.501\n次\n');
console.log('Timed transcript exports passed.');
