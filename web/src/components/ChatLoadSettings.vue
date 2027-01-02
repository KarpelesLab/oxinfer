<script setup>
import { computed } from 'vue';
import { chatControls } from '../lib/loadOptions.js';
const fields = defineModel({ required: true });
const props = defineProps({ defaults: Object });
const defaults = computed(() => props.defaults || {});
const count = computed(() => Object.values(chatControls(fields.value)).filter(Boolean).length);
const draft = computed(() => ['auto', 'file'].includes(fields.value.speculation));
const lookup = computed(() => fields.value.speculation === 'lookup' || (fields.value.speculation !== 'plain' && fields.value.lookup === 'on'));
const sessions = computed(() => Number(fields.value.parallel || defaults.value.parallel));
const width = computed(() => Number(fields.value.max_batch || defaults.value.max_batch));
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
        <select class="field" v-model="fields.stream">
          <option :value="undefined">Automatic</option>
          <option value="on">Stream from storage</option><option value="off">Disable streaming</option>
        </select>
      </label>
      <label class="block">Memory for planning (GB)<input class="field" v-model.trim="fields.memory_limit_gb" inputmode="decimal" placeholder="Automatic" /></label>
      <template v-if="fields.stream === 'on'">
        <label class="block">Streaming budget (GB)<input class="field" v-model.trim="fields.cache_budget_gb" inputmode="decimal" placeholder="Automatic" /></label>
        <label class="block">Expert cache (MiB)<input class="field" v-model.trim="fields.expert_cache_mb" inputmode="decimal" placeholder="Automatic" /></label>
        <label class="block">Resident weights (MiB)<input class="field" v-model.trim="fields.resident_mb" inputmode="decimal" placeholder="Automatic" /></label>
        <label class="block">Read-ahead (MiB)<input class="field" v-model.trim="fields.prefetch_mb" inputmode="decimal" placeholder="Automatic" /></label>
        <label class="block">Predict next experts
          <select class="field" v-model="fields.expert_predict">
            <option :value="undefined">Engine default</option>
            <option value="on">On</option><option value="off">Off</option>
          </select>
        </label>
      </template>
    </div>
    <p v-if="fields.memory_limit_gb" class="hint">This guides streaming decisions on supported models. Total memory use can exceed the planning budget.</p>
    <p v-if="fields.expert_predict === 'on' && fields.stream === 'on'" class="hint">Predicting the next layer’s experts can reduce stalls or increase disk traffic. Check actual throughput and cache hits in Status.</p>
    <p v-if="fields.stream === 'on'" class="hint">Streaming trades storage reads for less resident memory. The expert cache keeps recently used routed weights in host memory on supported models.</p>
    <details class="group">
      <summary>Drafts and verification</summary>
      <p class="hint">A model can propose several tokens at once and check them in a single pass. Automatic settings depend on the checkpoint and device.</p>
      <label class="block">Speculative decoding
        <select class="field" v-model="fields.speculation">
          <option :value="undefined">Engine default</option>
          <option value="plain">Plain decoding</option>
          <option value="lookup">Prompt lookup only</option>
          <option value="mtp">Multi-token prediction (MTP)</option>
          <option value="auto">Require a matching DSpark draft</option>
          <option value="file">Choose a draft checkpoint</option>
        </select>
      </label>
      <template v-if="fields.speculation === 'mtp'">
        <p class="hint">Requires an MTP layer. Supported families include Qwen3.5, Qwen3.8, Qwen4, Mistral 5, Inkling-2 and GLM-5.3 or 5.4.</p>
        <label class="block">MTP checkpoint (optional)
          <input class="field" v-model.trim="fields.mtp_source" placeholder="Use the model’s own weights" spellcheck="false" autocomplete="off" />
        </label>
      </template>
      <template v-else-if="draft">
        <p class="hint" v-if="fields.speculation === 'auto'">Find a matching draft beside the model, in the server cache or by downloading it. Loading fails if none is available.</p>
        <label v-else class="block">Draft checkpoint
          <input class="field" v-model.trim="fields.draft_source" placeholder="Server path or repository" spellcheck="false" autocomplete="off" />
        </label>
        <p class="hint">Use a compatible DSpark draft or the Gemma 4 assistant. DSpark support includes Qwen, Gemma 4, Muse Glimmer, Mistral Large 4 and DeepSeek V4. Drafts require extra memory and may be slower.</p>
        <div class="settings-grid">
          <label class="block">DSpark device
            <select class="field" v-model="fields.draft_device">
              <option :value="undefined">Automatic</option>
              <option value="cpu">CPU</option><option value="gpu">GPU</option>
            </select>
          </label>
          <label class="block">Minimum draft probability<input class="field" v-model.trim="fields.draft_p_min" inputmode="decimal" placeholder="0–1" /></label>
          <label class="block">Minimum draft confidence<input class="field" v-model.trim="fields.draft_conf_min" inputmode="decimal" placeholder="0–1" /></label>
        </div>
        <p class="hint">DSpark can stop before a low-probability prediction. The confidence threshold uses a separate confidence head where available. Zero turns a threshold off.</p>
      </template>
      <div class="settings-grid" v-if="draft || fields.speculation === 'mtp'">
        <label class="block">Draft length (tokens)<input class="field" v-model.trim="fields.draft_tokens" inputmode="numeric" placeholder="Model default" /></label>
        <label class="block">Length policy
          <select class="field" v-model="fields.draft_fixed">
            <option :value="undefined">Engine default</option>
            <option value="on">Fixed</option>
          </select>
        </label>
      </div>
      <template v-if="fields.speculation !== 'plain'">
        <div class="settings-grid">
          <label v-if="fields.speculation !== 'lookup'" class="block">Prompt lookup
            <select class="field" v-model="fields.lookup">
              <option :value="undefined">Engine default</option>
              <option value="on">On</option><option value="off">Off</option>
            </select>
          </label>
          <label class="block">Verification
            <select class="field" v-model="fields.fast_verify">
              <option :value="undefined">Automatic</option>
              <option value="off">Exact</option><option value="on">Fast batched</option>
            </select>
          </label>
        </div>
        <p class="hint" v-if="fields.fast_verify === 'on'">Fast verification can change greedy output when two tokens have similar scores.</p>
      </template>
      <template v-if="lookup">
        <p class="hint">Prompt lookup proposes text that followed a matching passage earlier in the conversation. It needs no extra model.</p>
        <div class="settings-grid">
          <label class="block">Lookup length (tokens)<input class="field" v-model.trim="fields.lookup_tokens" inputmode="numeric" placeholder="10" /></label>
          <label class="block">Minimum match (tokens)<input class="field" v-model.trim="fields.lookup_min_match" inputmode="numeric" placeholder="2" /></label>
          <label class="block">Skip rejected drafts
            <select class="field" v-model="fields.lookup_memory">
              <option :value="undefined">Engine default</option>
              <option value="on">On</option><option value="off">Off</option>
            </select>
          </label>
        </div>
      </template>
    </details>
    <details class="group">
      <summary>Prompt reuse</summary>
      <div class="settings-grid">
        <label class="block">Reuse policy
          <select class="field" v-model="fields.prompt_reuse">
            <option :value="undefined">Engine default</option>
            <option value="exact">Exact pass boundaries</option><option value="any">Longest matching prefix</option>
          </select>
        </label>
        <label class="block">Prompt checkpoints<input class="field" v-model.trim="fields.prompt_checkpoints" inputmode="numeric" placeholder="2" /></label>
      </div>
      <p v-if="fields.prompt_reuse === 'any'" class="hint">Reusing more tokens can speed up later turns. Rounding may change the reply compared with a fresh session.</p>
      <p class="hint">In-memory checkpoints save work after an edit on supported models. Each one uses memory per session. Zero disables checkpoints.</p>
      <label class="block">Disk prompt cache
        <select class="field" v-model="fields.prompt_storage">
          <option :value="undefined">Server default{{ defaults.prompt_cache_enabled == null ? '' : defaults.prompt_cache_enabled ? ' (on)' : ' (off)' }}</option>
          <option value="none">Off</option><option value="auto">Standard directory</option>
          <option value="dir">Choose server directory</option>
        </select>
      </label>
      <template v-if="fields.prompt_storage !== 'none'">
        <p class="hint">Snapshots can reveal prompt content. They can be reused across processes and restarts on the same server.</p>
        <template v-if="fields.prompt_storage === 'dir'">
          <label class="block">Private cache directory<input class="field" v-model.trim="fields.prompt_directory" placeholder="Path on the selected server" spellcheck="false" autocomplete="off" /></label>
          <p class="hint">Choose a dedicated directory. The server can change its permissions to make it private.</p>
        </template>
        <div class="settings-grid">
          <label class="block">Disk cache limit (GB)<input class="field" v-model.trim="fields.prompt_cache_gb" inputmode="decimal" :placeholder="defaults.prompt_cache_gb ?? 'Server default'" /></label>
          <label class="block">Minimum cached prompt (tokens)<input class="field" v-model.trim="fields.prompt_cache_min_tokens" inputmode="numeric" placeholder="64" /></label>
        </div>
        <p v-if="fields.prompt_cache_gb" class="hint">The limit applies to the entire directory. Writing a snapshot can evict older entries from other models.</p>
      </template>
    </details>
    <details class="group">
      <summary>Weight mapping and vision</summary>
      <div class="settings-grid">
        <label class="block">Weight mapping
          <select class="field" v-model="fields.mmap">
            <option :value="undefined">Engine default</option>
            <option value="on">Map files into memory</option><option value="off">Copy into memory</option>
          </select>
        </label>
        <label v-if="fields.mmap === 'on'" class="block">Weight pages
          <select class="field" v-model="fields.preload">
            <option :value="undefined">Read on demand</option><option value="on">Read all at load</option>
          </select>
        </label>
      </div>
      <p v-if="fields.mmap === 'on'" class="hint">Mapping can shorten loading. Reading every page up front moves storage work out of the first request.</p>
      <label class="block">Vision projector
        <select class="field" v-model="fields.projector">
          <option :value="undefined">Use model defaults</option>
          <option value="none">Disable image input</option>
          <option value="file">Choose an mmproj GGUF</option>
        </select>
      </label>
      <label v-if="fields.projector === 'file'" class="block">Vision projector file
        <input class="field" v-model.trim="fields.projector_path" placeholder="Server path or org/repo/file.gguf" spellcheck="false" autocomplete="off" />
      </label>
      <p class="hint">Compatible GGUF models can use a separate vision projector. Choose the matching one for this checkpoint. The server can download repository files.</p>
    </details>
    <button type="button" class="link" :disabled="!Object.values(fields).some(Boolean)" @click="fields = {}">Reset performance settings</button>
  </details>
</template>

<style scoped>
.settings-grid { display: grid; gap: .4rem .9rem; grid-template-columns: repeat(auto-fit, minmax(min(100%, 12rem), 1fr)); }
.block, .field { min-width: 0; }
h4 { margin: 1rem 0 .4rem; }
.group { padding: .7rem 0; border-top: 1px solid var(--line); }
.settings-grid + .group, .hint + .group { margin-top: 1rem; }
.group summary { font-size: 1rem; }
</style>
