<script setup>
import OpenWith from './OpenWith.vue';
import SettingsPanel from './SettingsPanel.vue';
// Video jobs on the native backend. Use the pipeline advertised for the
// selected ID so aliases and remote models get the same controls.
import { computed, inject, onActivated, onDeactivated, onUnmounted, ref, shallowRef, watch } from 'vue';
import { store, fmtBytes, fmtSecs, modelsOf } from '../lib/native.js';
import { callbackIssue, currentJob, running, saveReplay, videoSeed } from '../lib/videoJobs.js';
import { validSeed } from '../lib/seed.js';
import CopyText from './CopyText.vue';
import { readSse } from '../lib/api.js';
import { appendMedia, expired, linkExpired, mediaUrl, releaseUrl } from '../lib/files.js';
import MediaInput from './MediaInput.vue';
import VideoOptions from './VideoOptions.vue';
import ModelPicker from './ModelPicker.vue';

const emit = defineEmits(['manage', 'busy']);

const model = computed({ get: () => store.chosen.video || '', set: (v) => (store.chosen.video = v) });
const prompt = ref('');
const notify = ref(false);
const callback = ref('');
const callbackError = computed(() => callbackIssue(callback.value));
function clearCallback() {
  notify.value = false;
  callback.value = '';
}
const seconds = ref('5');
const size = ref('');
const steps = ref('');
const seed = ref('');
const format = ref('mp4');
const first = ref(null);
const audio = ref(null);
const frames = ref(93);
const segments = ref(1);
const last = ref(null);
const refs = ref([]);
const videoOptions = ref(null);
let submission;
const working = ref(false);
const error = ref('');
const jobs = ref([]);
const selected = ref('');
const visible = ref(false);
const replays = shallowRef(new Map());
const deleting = ref('');
let timer = null;
let polling;
const active = computed(() => working.value || jobs.value.some(running));
watch(active, (value) => emit('busy', value));

const job = computed(() => jobs.value.find((j) => j.id === selected.value));

const jobSeed = computed(() => videoSeed(job.value));
const replay = computed(() => replays.value.get(selected.value)?.form);
const selectedModel = computed(() => modelsOf('video').find((m) => m.id === model.value));
const pipeline = computed(() => selectedModel.value?.video_pipeline || 'h3');
const caps = computed(() => selectedModel.value?.capabilities);
const known = computed(() => Array.isArray(caps.value) && caps.value.length > 0);
const images = computed(() => !known.value || caps.value.includes('image-input') || caps.value.includes('image-to-video'));
const refsOnly = computed(() => pipeline.value === 'h3' && !!caps.value?.includes('video-input') && !caps.value.includes('text-to-video'));
const media = computed(() => !known.value || images.value || caps.value.includes('video-input') || caps.value.includes('audio-input'));
const magi = computed(() => pipeline.value === 'magi2-preview');
const joi = computed(() => pipeline.value === 'joi');
const longcat = computed(() => pipeline.value === 'longcat-avatar');
const avatar = computed(() => longcat.value || joi.value);
const totalFrames = computed(() => frames.value + (segments.value - 1) * (frames.value - 13));
const validClips = computed(() =>
  Number.isInteger(frames.value) && frames.value >= 5 && frames.value <= 93 && frames.value % 4 === 1 &&
  Number.isInteger(segments.value) && segments.value >= 1 && (segments.value === 1 || frames.value > 13) &&
  totalFrames.value <= 1441,
);
const badSeed = computed(() => !joi.value && seed.value !== '' && !validSeed(seed.value));
const ready = computed(() => {
  if (!model.value || working.value || badSeed.value || callbackError.value) return false;
  if (joi.value) return !!first.value;
  if (refsOnly.value && !refs.value.length) return false;
  return !!prompt.value.trim() && (!longcat.value || (audio.value && validClips.value));
});
watch([model, pipeline], () => {
  clearCallback();
  first.value = last.value = audio.value = null;
  refs.value = [];
  seconds.value = magi.value ? '10' : '5';
  size.value = steps.value = '';
  error.value = '';
});

// An explicit handoff from Files can switch between two mutually
// exclusive inputs while this page is cached.
const incoming = inject('openingFile', null);
watch(() => incoming?.value?.target, (target) => {
  if (target === 'first') refs.value = [];
  if (target === 'references') first.value = last.value = null;
});

const STAGE = {
  preparing: 'Preparing inputs',
  receiving: 'Receiving the finished clip',
  text: 'Encoding the prompt',
  audio: 'Encoding the speech',
  queued: 'Queued',
  waiting: 'Waiting for the model to be free',
  downloading: 'Downloading the model',
  loading: 'Loading the model',
  generating: 'Encoding the prompt and denoising',
  decoding: 'Decoding the frames and the soundtrack',
  encoding: 'Writing the video',
  cancelling: 'Cancelling',
  completed: 'Done',
  failed: 'Failed',
  cancelled: 'Cancelled',
};

function stageLine(j) {
  let s = STAGE[j.stage] || j.stage;
  if (j.stage === 'generating' && j.steps) s = `Denoising: step ${j.step} of ${j.steps}`;
  if (j.stage === 'downloading' && j.download) s += `: ${j.download.file} ${fmtBytes(j.download.done)}${j.download.total ? ` of ${fmtBytes(j.download.total)}` : ''}`;
  if (j.elapsed) s += ` · ${fmtSecs(j.elapsed)}`;
  return s;
}

function stopPoll() {
  polling?.abort();
  polling = null;
}

async function refreshJobs() {
  if (polling || (!visible.value && !active.value)) return;
  polling = new AbortController();
  const { signal } = polling;
  try {
    const r = await store.api.get('v1/videos?limit=50', { signal });
    if (signal.aborted) return;
    const live = new Map(jobs.value.map((j) => [j.id, j]));
    jobs.value = r.data.map((j) => currentJob(live.get(j.id), j));
    // Do not download older clips just because the page was opened.
    if (!job.value) selected.value = jobs.value.find(running)?.id || '';
    const ids = new Set(jobs.value.map(j => j.id));
    for (const id of replays.value.keys()) if (!ids.has(id)) replays.value.delete(id);
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    if (!signal.aborted) polling = null;
  }
}

// Stream only the selected job. The list poll keeps the others current
// without consuming one HTTP connection per queued request.
watch(() => visible.value && running(job.value) ? job.value.id : '', async (id, _, cleanup) => {
  if (!id) return;
  const ctl = new AbortController();
  cleanup(() => ctl.abort());
  try {
    const r = await store.api.raw(`v1/videos/${encodeURIComponent(id)}/events`, { signal: ctl.signal });
    await readSse(r, (event, data) => {
      if (ctl.signal.aborted) return false;
      if (event !== 'video') return;
      const v = JSON.parse(data);
      const i = jobs.value.findIndex((j) => j.id === id);
      if (i >= 0 && v.id === id) jobs.value[i] = currentJob(jobs.value[i], v);
    });
  } catch {
    // The list continues to refresh on disconnect.
  }
});

function form() {
  const f = new FormData();
  f.append('model', model.value);
  if (notify.value && callback.value.trim()) f.append('callback_url', callback.value.trim());
  if (prompt.value.trim()) f.append('prompt', prompt.value.trim());
  if (first.value && !refsOnly.value && (avatar.value || images.value)) appendMedia(f, 'first_frame', first.value);
  if (pipeline.value !== 'h3' && audio.value) appendMedia(f, 'audio_input', audio.value);
  if (!longcat.value && !(joi.value && audio.value) && seconds.value) f.append('seconds', seconds.value);
  if (joi.value) return f;
  if (!(longcat.value && first.value) && size.value.trim()) f.append('size', size.value.trim());
  if (seed.value !== '') f.append('seed', seed.value);
  f.append('response_format', format.value);
  if (longcat.value) {
    f.append('frames', frames.value);
    f.append('segments', segments.value);
  } else {
    if (steps.value) f.append('steps', steps.value);
    if (last.value && images.value && !refsOnly.value) appendMedia(f, 'last_frame', last.value);
    if (images.value && (pipeline.value === 'h3' || magi.value)) for (const r of refs.value) appendMedia(f, 'references[]', r);
    videoOptions.value?.apply(f);
  }
  return f;
}

async function generate(saved) {
  if (working.value || (!saved && !ready.value)) return;
  error.value = '';
  working.value = true;
  submission = new AbortController();
  const notifying = !saved && notify.value && !!callback.value.trim();
  try {
    const body = saved || form();
    if (!saved) clearCallback();
    const { signal } = submission;
    const r = await (await store.api.raw('v1/videos', { method: 'POST', body, signal })).json();
    if (signal.aborted) return;
    stopPoll();
    replays.value = saveReplay(replays.value, r, body);
    jobs.value = [currentJob(null, r), ...jobs.value.filter(j => j.id !== r.id)];
    selected.value = r.id;
  } catch (e) {
    if (e.name !== 'AbortError') {
      // Keep a reflected callback address out of the error retained by this view.
      error.value = notifying && /https:/i.test(e.message)
        ? 'The server rejected this submission. Check the callback URL or try without a notification.'
        : e.message;
    }
  }
  working.value = false;
  submission = null;
}

async function cancel(j) {
  try {
    await store.api.post(`v1/videos/${encodeURIComponent(j.id)}/cancel`, {});
  } catch (e) {
    error.value = e.message;
  }
}

async function remove(j) {
  try {
    await store.api.raw(`v1/videos/${encodeURIComponent(j.id)}`, { method: 'DELETE' });
    stopPoll();
    replays.value.delete(j.id);
    deleting.value = '';
    jobs.value = jobs.value.filter((x) => x.id !== j.id);
    if (selected.value === j.id) selected.value = jobs.value.find(running)?.id || '';
  } catch (e) {
    error.value = e.message;
  }
}

// ---- the player ------------------------------------------------------------------------------
// has_audio describes the clip. Only variants.audio offers a separate WAV.
// Fetch that file on demand and abort stale downloads on a selection change.
const player = ref(null);
const mediaElement = ref(null);
const loadingPlayer = ref(false);
const EXT = { 'video/mp4': 'mp4', 'video/webm': 'webm', 'video/x-msvideo': 'avi', 'audio/wav': 'wav' };
let playback;

async function content(id, variant, signal) {
  const mode = store.api.files.reference(true) ? '&file_mode=reference' : '';
  const r = await store.api.raw(`v1/videos/${encodeURIComponent(id)}/content?variant=${variant}${mode}`, { signal });
  return store.api.files.media(r);
}

async function openPlayer(j) {
  playback = new AbortController();
  const { signal } = playback;
  loadingPlayer.value = true;
  try {
    const audioOnly = j.variants?.audio && !j.variants.video;
    const blob = await content(j.id, audioOnly ? 'audio' : 'video', signal);
    if (signal.aborted) return;
    const ext = audioOnly ? 'wav' : (EXT[blob.type] || 'mp4');
    player.value = { id: j.id, file: blob, url: mediaUrl(blob), ext, audioOnly, bytes: blob.size, busy: false };
  } catch (e) {
    if (!signal.aborted) error.value = `The video could not be opened (${e.message}).`;
  } finally {
    if (!signal.aborted) loadingPlayer.value = false;
  }
}

async function downloadAudio() {
  const { signal } = playback;
  const p = player.value;
  if (p.busy) return;
  p.busy = true;
  try {
    if (!p.wavUrl) {
      const wav = await content(p.id, 'audio', signal);
      if (signal.aborted) return;
      p.wavUrl = mediaUrl(wav);
    }
    const a = document.createElement('a');
    a.href = p.wavUrl;
    a.download = 'oxinfer-video.wav';
    a.click();
  } catch (e) {
    if (!signal.aborted) error.value = e.message;
  } finally {
    p.busy = false;
  }
}

function closePlayer() {
  playback?.abort();
  loadingPlayer.value = false;
  if (player.value) {
    releaseUrl(player.value.url);
    if (player.value.wavUrl) releaseUrl(player.value.wavUrl);
    player.value = null;
  }
}

// Avoid creating another server file on every visit. A newly completed
// job waits for this view to be visible before fetching its content.
watch([() => job.value?.status === 'completed' ? job.value.id : '', visible], ([id, shown]) => {
  const p = player.value;
  if (p && id === p.id && (!p.file || (!expired(p.file) && !linkExpired(p.file)))) return;
  closePlayer();
  if (id && shown) openPlayer(job.value);
});

onActivated(() => {
  window.addEventListener('pagehide', clearCallback);
  visible.value = true;
  refreshJobs();
  timer ??= setInterval(refreshJobs, 5000);
});
onDeactivated(() => {
  window.removeEventListener('pagehide', clearCallback);
  clearCallback();
  mediaElement.value?.pause();
  visible.value = false;
  deleting.value = '';
  if (!active.value) stopPoll();
});
onUnmounted(() => {
  window.removeEventListener('pagehide', clearCallback);
  submission?.abort();
  clearInterval(timer);
  stopPoll();
  closePlayer();
});
</script>

<template>
  <main class="layout">
    <SettingsPanel :summary="model" :required="!model">
      <ModelPicker v-model="model" kind="video" title="Video model" @manage="emit('manage')" />
      <section :key="model + ':' + pipeline" aria-labelledby="video-set-h">
        <h2 id="video-set-h">{{ avatar ? 'Talking avatar' : 'Settings' }}</h2>
        <template v-if="avatar">
          <MediaInput v-model="first" accept="image" target="portrait" testid="portrait" :label="joi ? 'Portrait (required)' : 'Portrait (optional)'" />
          <MediaInput v-model="audio" accept="audio" target="speech-track" testid="speech" :label="longcat ? 'Speech (required)' : 'Speech (optional)'" />
        </template>
        <template v-if="longcat">
          <label class="inline">Frames per clip <input v-model="frames" class="num" type="number" min="5" max="93" step="4" /></label>
          <label class="inline">Clips <input v-model="segments" class="num" type="number" min="1" step="1" /></label>
          <p v-if="validClips" class="hint">{{ totalFrames }} frames · {{ (totalFrames / 25).toFixed(2) }} s at 25 fps · 8 steps per clip. {{ first ? 'The portrait sets the size.' : 'Use the prompt to describe your speaker.' }}</p>
          <p v-else class="error" role="alert">Choose 5, 9, 13, …, 93 frames. Multiple clips need at least 17 frames each and overlap by 13. Maximum total 1,441 frames.</p>
        </template>
        <label v-else-if="!joi || !audio" class="inline">Seconds <input v-model="seconds" class="num" type="number" :min="joi ? 0.1 : 0.5" :max="joi ? 60 : 15" :step="joi ? 0.1 : 0.5" /></label>
        <p v-if="joi" class="hint">{{ audio ? 'Speech sets the clip length.' : 'Add speech or choose the length of a silent clip.' }} Joi returns an MP4.</p>
        <label v-if="!joi && !(longcat && first)" class="inline">Size <input v-model="size" class="num wide" type="text" :placeholder="longcat ? '832x480' : magi ? '896x512' : 'auto'" spellcheck="false" /></label>
        <label v-if="!avatar" class="inline">Steps <input v-model="steps" class="num" type="number" min="2" max="200" :placeholder="magi ? '100' : 'auto'" /></label>
        <label v-if="!joi" class="inline">File
          <select v-model="format" aria-label="Video file format">
            <option value="mp4">MP4 (H.264 + AAC)</option>
            <option value="webm">WebM (VP9 + Opus)</option>
            <option value="avi">AVI (Motion JPEG + PCM)</option>
          </select>
        </label>
        <label v-if="!joi" class="block">Seed
          <input v-model.trim="seed" class="field" type="text" inputmode="numeric" :aria-invalid="badSeed" :placeholder="longcat || magi ? '42' : 'Random'" />
        </label>
        <p v-if="badSeed" class="error" role="alert">Choose a whole number from 0 to 18446744073709551615 or leave the seed empty.</p>
        <template v-if="!avatar">
          <p v-if="pipeline === 'h3'" class="hint">MiniMax-H3 uses 24 fps, rounded up to 17 n + 5 frames, and sizes in multiples of 32. It works best at 5 to 15 seconds.</p>
          <MediaInput v-if="images && !refsOnly && !refs.length" v-model="first" accept="image" target="first" label="First frame" />
          <MediaInput v-if="images && magi && !first" v-model="refs" accept="image" label="Reference images" multiple />
          <MediaInput v-if="images && !refsOnly && !magi && !refs.length" v-model="last" accept="image" label="Last frame" />
          <template v-if="pipeline === 'h3' && !first && !last && (!known || refsOnly || caps.includes('video-input'))">
            <MediaInput v-model="refs" accept="image,audio,video" target="references" label="References (Ref2VA)" multiple />
            <p class="hint">Use a model set up from the release's Ref2VA/ folder and list references in the order the prompt names them.</p>
          </template>
          <VideoOptions :key="model + ':' + pipeline" ref="videoOptions" :pipeline="pipeline" :media="media" />
        </template>
      </section>
    </SettingsPanel>

    <section class="pane" aria-label="Video">
      <div class="stack">
        <h2>{{ joi ? 'Motion prompt (optional)' : 'Prompt' }}</h2>
        <textarea v-model="prompt" class="field big" rows="4" aria-label="Prompt" :placeholder="avatar ? 'The speaker smiles and nods gently…' : 'A red fox trots across a snowy clearing at dawn, its breath steaming…'"></textarea>
        <div class="callback">
          <label class="inline">
            <input type="checkbox" v-model="notify" :disabled="working" @change="callback = ''" />
            Notify a service when this job ends
          </label>
          <template v-if="notify">
            <label class="block">Callback URL (optional)
              <input v-model="callback" class="field" type="url" autocomplete="off" autocapitalize="none" spellcheck="false"
                placeholder="https://example.org/video" aria-describedby="callback-hint" :aria-invalid="!!callbackError" />
            </label>
            <p id="callback-hint" class="hint">Use an HTTPS address. Public destinations are allowed by default. The server sends one JSON POST with job details, status and paths to check the job and fetch a successful result. It omits the prompt and API credentials. Leave blank to skip. <strong>Run again</strong> skips notifications.</p>
            <p v-if="callbackError" class="error" role="alert">{{ callbackError }}</p>
          </template>
        </div>
        <div>
          <button type="button" class="primary" :disabled="!ready" data-testid="video-generate" @click="generate()">{{ working ? 'Starting…' : 'Generate video' }}</button>
        </div>
        <p v-if="!model" class="hint">Select a video model or set one up in Models.</p>
        <button v-if="working" type="button" class="link" @click="submission?.abort()">Cancel upload</button>
        <p v-if="error" class="error" role="alert">{{ error }}</p>

        <div v-if="job" class="job" data-testid="video-job">
          <p class="title"><strong>{{ job.prompt || job.model }}</strong></p>
          <p class="hint">{{ job.model }}<template v-if="job.node"> on <span :title="job.node_id">{{ job.node }}</span></template>
            · {{ job.size || 'auto size' }}<template v-if="job.seconds"> · {{ job.seconds }} s</template>
            <template v-if="job.frames"> · {{ job.frames }} frames<template v-if="job.fps"> at {{ job.fps }} fps</template></template>
            <template v-if="job.requested_steps"> · {{ job.requested_steps }} steps requested</template>
            <template v-if="job.elapsed != null && !running(job)"> · {{ fmtSecs(job.elapsed) }} elapsed</template>
          </p>
          <div class="row-actions wrap replay">
            <span v-if="jobSeed" class="hint">Seed {{ jobSeed }}</span>
            <button v-if="jobSeed && !joi" type="button" class="link" @click="seed = jobSeed">Reuse seed</button>
            <CopyText v-if="job.prompt" :text="job.prompt" label="Copy video prompt" caption="Copy prompt" />
            <button v-if="replay && !running(job)" type="button" class="quiet" :disabled="working" @click="generate(replay)"
              title="Submit the same inputs, settings and seed to this job’s model">Run again</button>
          </div>
          <template v-if="['queued', 'in_progress'].includes(job.status)">
            <div class="bar" role="progressbar" :aria-valuenow="job.progress" aria-valuemin="0" aria-valuemax="100"><div class="fill" :style="{ width: `${job.progress}%` }"></div></div>
            <p class="status" role="status" data-testid="video-stage">{{ job.progress }}% · {{ stageLine(job) }}</p>
            <button type="button" class="quiet" @click="cancel(job)">Cancel</button>
          </template>
          <p v-else-if="job.status !== 'completed'" :class="job.status === 'failed' ? 'error' : 'status'" role="status">{{ STAGE[job.status] }}{{ job.error ? `: ${job.error.message}` : '' }}</p>
          <template v-else>
            <p v-if="loadingPlayer" class="working" role="status">Opening the video…</p>
            <div v-if="player" class="player-box">
              <audio v-if="player.audioOnly" ref="mediaElement" :src="player.url" controls></audio>
              <video v-else ref="mediaElement" :src="player.url" controls playsinline class="screen" data-testid="video-player"></video>
              <p class="hint">
                <template v-if="!player.audioOnly">{{ job.has_audio ? 'With sound' : 'Silent' }} · </template> {{ (player.bytes / 1e6).toFixed(1) }} MB ·
                <a :href="player.url" :download="'oxinfer-video.' + player.ext">Download {{ player.ext.toUpperCase() }}</a>
                <template v-if="!player.audioOnly && job.variants?.audio"> · <button type="button" class="link" :disabled="player.busy" @click="downloadAudio">{{ player.busy ? 'Fetching WAV…' : 'Download WAV' }}</button></template>
              </p>
              <OpenWith :file="player.file" :name="'oxinfer-video.' + player.ext" from="video" />
            </div>
          </template>
        </div>

        <template v-if="jobs.length">
          <h2>Videos</h2>
          <p v-if="!job" class="hint">Select a job to see its settings or preview a finished clip.</p>
          <ul class="plain list">
            <li v-for="j in jobs" :key="j.id" :class="{ on: j.id === selected }">
              <button type="button" class="link" @click="selected = j.id">{{ j.prompt?.length > 70 ? `${j.prompt.slice(0, 70)}…` : j.prompt || j.model }}</button>
              <span class="hint"> · {{ j.status === 'in_progress' || j.status === 'queued' ? `${j.progress}%` : STAGE[j.status] }}</span>
              <span v-if="deleting === j.id" class="row-actions wrap">
                {{ running(j) ? 'Stop this job and delete it?' : 'Delete this job and its files?' }}
                <button type="button" class="quiet" @click="remove(j)">Confirm deletion</button>
                <button type="button" class="link" @click="deleting = ''">Keep</button>
              </span>
              <button v-else type="button" class="link" @click="deleting = j.id">Delete</button>
            </li>
          </ul>
        </template>
        <p v-else class="empty">Once a job starts you can leave this page and return to see the result.</p>
      </div>
    </section>
  </main>
</template>

<style scoped>
.callback { max-width: 68ch; min-width: 0; }
.callback .block { grid-template-columns: minmax(0, 1fr); }
.callback input[type=url] { min-width: 0; }
.big {
  max-width: 68ch;
  resize: vertical;
}
.wide {
  width: 7rem;
}
.job {
  padding: 0.75rem 0;
  border-bottom: 1px solid var(--line);
  max-width: 72ch;
}
.title, .job, .list li { overflow-wrap: anywhere; }
.replay { margin-block: 0.5rem; }
.title {
  margin: 0 0 0.2rem;
}
.screen {
  display: block;
  /* Small videos scaled up for a look; large ones fit the column. */
  width: min(100%, 640px);
  height: auto;
  background: #000;
  border-radius: 4px;
}
.list li {
  padding: 0.25rem 0;
}
.list li.on > .link:first-child {
  font-weight: 700;
}
.list .link + .hint + .link {
  margin-left: 0.75rem;
}
</style>
