<script setup>
import { computed } from 'vue';
import { decodingDefaults, fallbackSettings, usesBeam } from '../lib/transcription.js';

const d = defineModel({ required: true });
const props = defineProps({ search: Boolean, whisper: Boolean, small: Boolean, multiple: Boolean, seedable: Boolean, cohere: Boolean, nemotron: Boolean });
const schedule = computed(() => props.whisper && !!d.value.temperatures.trim());
const beam = computed(() => props.search && usesBeam(d.value, props.whisper));
function clearRetries() {
  for (const key of Object.keys(fallbackSettings)) d.value[key] = '';
}
</script>

<template>
  <p v-if="schedule" class="hint">Temperatures · {{ d.temperatures }}</p>
  <label v-else class="inline">Temperature <input v-model.number="d.temperature" class="num" type="number" min="0" max="2" step="any" placeholder="0" /></label>
  <label v-if="beam" class="inline">Beam size <input v-model.number="d.beam_size" class="num" type="number" min="1" max="32" placeholder="1" /></label>
  <details v-if="search || seedable" class="more">
    <summary>Decoding options</summary>
    <template v-if="search">
      <label v-if="beam && d.beam_size" class="inline">Beam patience <input v-model.number="d.patience" class="num" type="number" min="0" step="any" placeholder="1" /></label>
      <label class="inline">Best of <input v-model.number="d.best_of" class="num" type="number" min="1" max="32" placeholder="1" /></label>
      <label class="inline">Length penalty <input v-model.number="d.length_penalty" class="num" type="number" min="0" max="1" step="any" placeholder="auto" /></label>
      <p class="hint">Beam search applies at zero temperature. Best of ranks samples at higher temperatures, including fallback attempts.</p>
    </template>
    <template v-if="small">
      <label class="inline">Maximum output tokens <input v-model.number="d.max_tokens" class="num" type="number" min="1" max="16383" placeholder="2048" /></label>
      <label class="inline">Top P <input v-model.number="d.top_p" class="num" type="number" min="0" max="1" step="any" placeholder="1" /></label>
      <label class="inline">Top K <input v-model.number="d.top_k" class="num" type="number" min="0" placeholder="0" /></label>
    </template>
    <template v-if="seedable">
      <label class="block">Sampling seed<input class="field" inputmode="numeric" v-model.trim="d.seed" placeholder="0" autocomplete="off" /></label>
      <p class="hint">The seed affects sampling above zero temperature.</p>
    </template>
    <label v-if="cohere || nemotron" class="inline">Maximum new tokens <input v-model.number="d.max_new_tokens" class="num" type="number" min="1" max="4096" placeholder="auto" /></label>
    <template v-if="whisper">
      <label v-if="multiple" class="inline">Decode at once <input v-model.number="d.batch_size" class="num" type="number" min="1" max="32" placeholder="8" /></label>
      <p v-if="multiple" class="hint">Fewer simultaneous recordings need less memory.</p>
      <h3>Long recordings</h3>
      <label class="inline"><input type="checkbox" v-model="d.condition_on_prev_tokens" /> Use previous text as context</label>
      <label class="inline">Tokens per window <input v-model.number="d.max_new_tokens" class="num" type="number" min="1" max="448" placeholder="auto" /></label>
      <label class="block">Force the transcript to start with<input class="field" v-model="d.prefix" autocomplete="off" /></label>
      <h3>Fallback and silence</h3>
      <p class="hint">Retry a passage if the text is repetitive or the average log probability is low. Each retry uses the next temperature.</p>
      <button type="button" class="link" @click="Object.assign(d, fallbackSettings)">Use Whisper fallback</button>
      <label class="block">Retry temperatures<input class="field" v-model="d.temperatures" placeholder="Use a single temperature" /></label>
      <label class="inline">Compression ratio <input v-model.number="d.compression_ratio_threshold" class="num" type="number" min="0" step="any" placeholder="off" /></label>
      <label class="inline">Log probability <input v-model.number="d.logprob_threshold" class="num" type="number" max="0" step="any" placeholder="off" /></label>
      <label class="inline">Silence threshold <input v-model.number="d.no_speech_threshold" class="num" type="number" min="0" max="1" step="any" placeholder="off" /></label>
      <p class="hint">Skip passages above the silence threshold when the average log probability falls below its threshold.</p>
      <button type="button" class="link" @click="clearRetries">Clear retries and thresholds</button>
    </template>
    <template v-if="whisper || cohere">
      <h3>Token suppression</h3>
      <label v-if="whisper" class="inline"><input v-model="d.suppress_blank" type="checkbox" /> Suppress initial blank or end</label>
      <label class="block">Excluded tokens
        <select class="field" v-model="d.suppress">
          <option value="default">Model defaults</option>
          <option value="none">Clear the default list</option>
          <option value="custom">Custom list</option>
        </select>
      </label>
      <label v-if="d.suppress === 'custom'" class="block">Excluded token IDs<input class="field" v-model="d.suppress_tokens" placeholder="Comma-separated IDs" /></label>
    </template>
    <button class="link reset" type="button" @click="d = decodingDefaults()">Reset decoding options</button>
  </details>
</template>

<style scoped>
h3 { margin: .95rem 0 .4rem; font-size: 1rem; }
.field, .block { min-width: 0; }
.reset { display: block; margin-top: .8rem; }
.hint { overflow-wrap: anywhere; }
</style>
