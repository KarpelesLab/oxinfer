<script>
export const defaultSchema = '{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}';

// Chat and Responses use different envelopes for the same schema.
export function replyFormat(type, source, responses = false) {
  if (!type) return;
  if (type === 'json_object') return { type };
  let schema;
  try { schema = JSON.parse(source); } catch { throw new Error('Enter a valid JSON schema.'); }
  if (!schema || typeof schema !== 'object' || Array.isArray(schema)) throw new Error('The schema must be a JSON object.');
  const spec = { name: 'reply', strict: true, schema };
  return responses ? { type, ...spec } : { type, json_schema: spec };
}
</script>

<script setup>
const format = defineModel('format');
const schema = defineModel('schema');
</script>

<template>
  <label class="block">Reply format
    <select class="field" v-model="format">
      <option value="">Text</option>
      <option value="json_object">JSON object</option>
      <option value="json_schema">JSON schema</option>
    </select>
  </label>
  <label v-if="format === 'json_schema'" class="block">Schema
    <textarea v-model="schema" class="field mono" rows="6" spellcheck="false"></textarea>
  </label>
</template>
