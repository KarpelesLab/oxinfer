<script setup>
import { computed } from 'vue';
const fields = defineModel({ required: true });
const props = defineProps({ defaults: Object });
const defaults = computed(() => props.defaults || {});
const count = computed(() => Object.values(fields.value).filter(Boolean).length);
const sessions = computed(() => Number(fields.value.parallel || defaults.value.parallel));
const width = computed(() => Number(fields.value.max_batch || defaults.value.max_batch));
function streamChanged() {
  if (fields.value.stream !== 'on') {
    delete fields.value.cache_budget_gb;
    delete fields.value.expert_cache_mb;
  }
}
</script>

<template>
  <details class="more">
    <summary>Performance and memory{{ count ? ' · ' + count + ' set' : '' }}</summary>
    <p class="hint">For chat engines. Leave fields empty to use automatic or server settings. The estimates above describe the catalog defaults.</p>
    <div class="settings-grid">
      <label class="block">Device
        <select class="field" v-model="fields.device">
          <option :value="undefined">Server default</option>
          <option value="cpu">CPU</option><option value="cuda">CUDA</option>
          <option value="metal">Metal</option><option value="vulkan">Vulkan</option>
        </select>
      </label>
      <label class="block">Context limit (tokens)<input class="field" v-model.trim="fields.max_context" inputmode="numeric" placeholder="Model limit" /></label>
      <label class="block">KV cache
        <select class="field" v-model="fields.kv_cache">
          <option :value="undefined">Automatic</option>
          <option value="f32">32-bit float</option><option value="f16">16-bit float</option><option value="q8">8-bit (Q8)</option>
        </select>
      </label>
      <label class="block">Prefill chunk (tokens)<input class="field" v-model.trim="fields.prefill_chunk" inputmode="numeric" placeholder="Automatic" /></label>
    </div>
    <p v-if="fields.device" class="hint">The first engine sets the process device. A running server may already have chosen one.</p>
    <p v-if="fields.kv_cache" class="hint">Smaller KV caches save memory on long conversations and can change output. Support depends on the engine.</p>
    <h4>Multiple requests</h4>
    <div class="settings-grid">
      <label class="block">Concurrent sessions<input class="field" v-model.trim="fields.parallel" inputmode="numeric" :placeholder="defaults.parallel ?? 'Server default'" /></label>
      <label class="block">Decode batch limit<input class="field" v-model.trim="fields.max_batch" inputmode="numeric" :placeholder="defaults.max_batch ?? 'Server default'" /></label>
      <label class="block">Prompt batch limit (tokens)<input class="field" v-model.trim="fields.prompt_rows" inputmode="numeric" :placeholder="defaults.prompt_rows ?? 'Server default'" /></label>
      <label class="block">Shared prompts (GiB)<input class="field" v-model.trim="fields.prompt_share" inputmode="decimal" :placeholder="defaults.prompt_share ?? 'Server default'" /></label>
      <label class="block">Decode time share (%)<input class="field" v-model.trim="fields.decode_share" inputmode="numeric" :placeholder="defaults.decode_share ?? 'Server default'" /></label>
    </div>
    <p class="hint">Sessions share weights and need their own context memory. Set a prompt limit or shared prompt space to zero to disable that feature. Decode time share reserves up to 95% of compute for replies while reading a long prompt.</p>
    <p v-if="sessions > 0 && width > 0" class="hint" role="status">Up to {{ Math.min(sessions, width) }} simultaneous decode rows.{{ sessions > width ? ' Increase the batch limit to let more sessions decode together.' : '' }}</p>
    <h4>Weights</h4>
    <div class="settings-grid">
      <label class="block">Weight streaming
        <select class="field" v-model="fields.stream" @change="streamChanged">
          <option :value="undefined">Automatic</option>
          <option value="on">Stream from storage</option><option value="off">Disable streaming</option>
        </select>
      </label>
      <template v-if="fields.stream === 'on'">
        <label class="block">Streaming budget (GB)<input class="field" v-model.trim="fields.cache_budget_gb" inputmode="decimal" placeholder="Automatic" /></label>
        <label class="block">Expert cache (MB)<input class="field" v-model.trim="fields.expert_cache_mb" inputmode="decimal" placeholder="Automatic" /></label>
      </template>
    </div>
    <p v-if="fields.stream === 'on'" class="hint">Streaming trades storage reads for less resident memory. The expert cache keeps recently used routed weights in host memory on supported models.</p>
    <button type="button" class="link" :disabled="!count" @click="fields = {}">Reset performance settings</button>
  </details>
</template>

<style scoped>
.settings-grid { display: grid; gap: .4rem .9rem; grid-template-columns: repeat(auto-fit, minmax(min(100%, 12rem), 1fr)); }
.block, .field { min-width: 0; }
h4 { margin: 1rem 0 .4rem; }
</style>
