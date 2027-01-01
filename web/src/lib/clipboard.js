// Browsers often omit the asynchronous clipboard API on a LAN HTTP origin.
// Only run from a user's Copy action. Leave explicit clipboard denials to
// the caller so it can show manual copy instructions.
export async function writeClipboard(text) {
  if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text);
  const focus = document.activeElement;
  const field = document.createElement('textarea');
  field.readOnly = true;
  field.tabIndex = -1;
  field.style.cssText = 'position:fixed;top:0;left:0;opacity:0;pointer-events:none';
  field.value = text;
  document.body.appendChild(field);
  try {
    field.focus({ preventScroll: true });
    field.select();
    if (!document.execCommand('copy')) throw new Error('Clipboard access is unavailable.');
  } finally {
    field.value = '';
    field.remove();
    focus?.focus?.({ preventScroll: true });
  }
}
