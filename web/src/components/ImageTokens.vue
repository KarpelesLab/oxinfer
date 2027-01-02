<script>
// Keep the field blank for the model's own image resolution. Some encoders
// accept only particular budgets, others use this as a soft upper bound.
export function imageTokenIssue(n) {
  return n === '' || (Number.isInteger(n) && n >= 0 && n <= 65536)
    ? '' : 'Choose a whole number of tokens per image from 0 to 65536.';
}
</script>
<script setup>
const value = defineModel();
</script>

<template>
  <label class="inline" title="Where supported, use fewer tokens for speed or more for detail. Leave blank for the model default. Gemma 4 accepts 70, 140, 280, 560 or 1120.">
    Tokens per image
    <input v-model="value" type="number" min="0" max="65536" class="num" placeholder="auto" :aria-invalid="!!imageTokenIssue(value)" />
  </label>
</template>
